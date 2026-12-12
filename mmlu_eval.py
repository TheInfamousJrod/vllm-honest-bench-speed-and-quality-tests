#!/usr/bin/env python3
"""Deterministic MMLU letter-logit accuracy gate (57 subjects x 20 = 1,140 questions) for any vLLM model."""
import argparse, json, math, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="Base URL of vLLM server (e.g. http://127.0.0.1:8000)")
ap.add_argument("--model", required=True, help="Served model ID from /v1/models")
ap.add_argument("--data", required=True, help="Path to mmlu_57x20.jsonl")
ap.add_argument("--out", required=True, help="Output JSON path")
ap.add_argument("--n", type=int, default=1140)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--assistant-prefix", default="auto",
                help="Raw token prefix appended after generation prompt ('auto' detects Inkling-2 special tokens or <think> models cleanly)")
a = ap.parse_args()


def load_api_key():
    envf = os.environ.get("WB_ENVF")
    if envf and os.path.exists(envf):
        for l in open(envf):
            if l.startswith("VLLM_API_KEY="):
                return l.split("=", 1)[1].strip()
    return os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""


KEY = load_api_key()
HDR = {"Content-Type": "application/json"}
if KEY:
    HDR["Authorization"] = "Bearer " + KEY
L = "ABCD"


def post(path, body, timeout=180):
    req = urllib.request.Request(a.base.rstrip("/") + path, json.dumps(body).encode(), HDR)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


rows = [json.loads(l) for l in open(a.data)][: a.n]

# Probe whether server's chat template accepts chat_template_kwargs={"reasoning_effort": "none", "enable_thinking": False}
NOTHINK_KWARGS = {"reasoning_effort": "none", "enable_thinking": False}
USE_NOTHINK = True
try:
    post("/tokenize", {
        "model": a.model, "messages": [{"role": "user", "content": "Hi"}],
        "add_generation_prompt": True, "chat_template_kwargs": NOTHINK_KWARGS,
    })
except Exception:
    USE_NOTHINK = False

if a.assistant_prefix == "auto":
    prefix_str = ""
    # Detect Inkling-2 native special-token format regardless of --served-model-name alias
    try:
        tok_probe = post("/tokenize", {
            "model": a.model, "add_special_tokens": False,
            "prompt": "<|message_model|><|content_thinking|>",
        })["tokens"]
        if len(tok_probe) == 2:
            prefix_str = "<|message_model|><|content_thinking|>Answer directly.<|end_message|><|message_model|><|content_text|>"
    except Exception:
        pass
    # If not Inkling-2, check whether the model emits <think> first on a 1-token probe
    if not prefix_str:
        try:
            tb = {"model": a.model, "messages": [{"role": "user", "content": "Answer A, B, C, or D only: 1+1=?\nA. 1\nB. 2\nC. 3\nD. 4"}], "add_generation_prompt": True}
            if USE_NOTHINK:
                tb["chat_template_kwargs"] = NOTHINK_KWARGS
            h0 = post("/tokenize", tb)["tokens"]
            r0 = post("/v1/completions", {"model": a.model, "prompt": h0, "max_tokens": 1, "temperature": 0})
            tok0 = (r0["choices"][0].get("text") or "").strip()
            if tok0 == "<think>":
                prefix_str = "<think>\n</think>\n"
        except Exception:
            pass
else:
    prefix_str = a.assistant_prefix

SUFFIX = (
    post("/tokenize", {"model": a.model, "add_special_tokens": False, "prompt": prefix_str})["tokens"]
    if prefix_str else []
)


def ask(r):
    subj = r["subject"].replace("_", " ")
    opts = "\n".join(f"{L[i]}. {c}" for i, c in enumerate(r["choices"]))
    q = (f"The following is a multiple choice question about {subj}.\n\n{r['question']}\n{opts}\n\n"
         "Answer with the letter of the correct option only.")
    for attempt in range(3):
        try:
            tok_body = {
                "model": a.model, "messages": [{"role": "user", "content": q}],
                "add_generation_prompt": True,
            }
            if USE_NOTHINK:
                tok_body["chat_template_kwargs"] = NOTHINK_KWARGS
            head = post("/tokenize", tok_body)["tokens"]
            res = post("/v1/completions", {
                "model": a.model, "prompt": head + SUFFIX,
                "max_tokens": 1, "temperature": 0, "logprobs": 20,
            })
            break
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return {"err": str(e)}
            time.sleep(1.5)
    lp = res["choices"][0]["logprobs"]["top_logprobs"][0]
    best = {}
    for tok, v in lp.items():
        k = tok.strip()
        if k in L and (k not in best or v > best[k]):
            best[k] = v
    pred = max(best, key=best.get) if best else None
    return {"pred": pred, "p": {k: round(math.exp(v), 6) for k, v in best.items()}}


t0 = time.perf_counter()
with ThreadPoolExecutor(a.workers) as ex:
    res = list(ex.map(ask, rows))
ok = sum(1 for r, o in zip(rows, res) if o.get("pred") == L[r["answer"]])
errs = sum(1 for o in res if "err" in o)
nolet = sum(1 for o in res if "err" not in o and o["pred"] is None)
subj = {}
for r, o in zip(rows, res):
    s = subj.setdefault(r["subject"], [0, 0])
    s[0] += int(o.get("pred") == L[r["answer"]])
    s[1] += 1
summary = {
    "accuracy": round(ok / len(rows), 5) if rows else 0.0,
    "correct": ok, "n": len(rows), "errors": errs, "no_letter": nolet,
    "seconds": round(time.perf_counter() - t0, 1),
    "assistant_prefix_tokens": len(SUFFIX),
}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({"summary": summary, "per_subject": subj, "results": res}))
print(json.dumps(summary))
if errs > 0 or not rows:
    raise SystemExit(1)
