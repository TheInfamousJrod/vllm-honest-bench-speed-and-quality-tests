#!/usr/bin/env python3
"""Test steps of honest-bench.sh, against one live OpenAI-compatible vLLM endpoint.

Steps:
1. Warm-up: short + 10K warm-up probes (eliminates cold JIT noise).
2. Chat-speed headline + 3-archetype decode breakdown (code / technical analysis / narrative prose,
   reporting both tok/s and engine ms/step to separate real speed from speculative acceptance).
3. SPEED-Bench via `vllm bench serve`: 1K at x1/x2/x4, 16K at x1 (1,024 output tokens, salted).
4. Context-size matrix (16K up to endpoint window): cold + warm runs, grading BOTH cold and warm
   fact recall, cached token hit %, reasoning vs content chars, and ms/step.
5. Agent-turn prefix reuse (~13K shared prefix) + warm 2-stream long-context concurrency (64K/32K).
6. Quality & integrity battery: 14 deterministic goldens, strict JSON format, repetition census,
   determinism, PLUS agentic checks (tool roundtrip, parallel tools, JSON schema, optional vision).
MMLU-1140 and GSM8K run from honest-bench.sh.
"""
import argparse, base64, hashlib, json, os, random, re, statistics, string, struct, subprocess, threading, time, urllib.error, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--tokenizer", "--snapshot", dest="tokenizer", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--no-speedbench", action="store_true")
ap.add_argument("--skip-vision", action="store_true")
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()

OUT = Path(a.out)


def _load_api_key():
    envf = os.environ.get("WB_ENVF")
    if envf and os.path.exists(envf):
        for l in open(envf):
            if l.startswith("VLLM_API_KEY="):
                return l.split("=", 1)[1].strip()
    return os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""


KEY = _load_api_key()
HDR = {"Content-Type": "application/json"}
if KEY:
    HDR["Authorization"] = "Bearer " + KEY
CLIENT = ["bash", os.path.join(os.environ.get("WB_HERE", str(Path(__file__).resolve().parent)), "client.sh")]
SM = a.smoke
NOTHINK = {"chat_template_kwargs": {"reasoning_effort": "none"}}
LOWTHINK = {"chat_template_kwargs": {"reasoning_effort": "low"}}


def call(path, body=None, timeout=180):
    req = urllib.request.Request(a.base + path, data=json.dumps(body).encode() if body else None, headers=HDR)
    return json.load(urllib.request.urlopen(req, timeout=timeout))


MODELS = call("/v1/models")["data"][0]
MODEL, MAXLEN = MODELS["id"], int(MODELS.get("max_model_len") or 131072)


def metric_sum(txt, name):
    m = re.findall(rf"^{re.escape(name)}(?:{{[^}}]*}})? ([0-9.e+-]+)$", txt, re.M)
    return sum(float(x) for x in m) if m else None


def metrics_text():
    return urllib.request.urlopen(a.base + "/metrics", timeout=10).read().decode()


def spec_counters():
    txt = metrics_text()
    return {n: metric_sum(txt, f"vllm:spec_decode_{n}_total") for n in ("num_drafts", "num_draft_tokens", "num_accepted_tokens")}


def acceptance(before, after):
    if not before.get("num_drafts") or after.get("num_drafts") is None:
        return None
    d = after["num_drafts"] - before["num_drafts"]
    acc = after["num_accepted_tokens"] - before["num_accepted_tokens"]
    t = after["num_draft_tokens"] - before["num_draft_tokens"]
    if d <= 0:
        return None
    return {
        "mean_acceptance_length": round(1 + acc / d, 3),
        "per_token_accept_rate": round(acc / t, 4) if t else None,
        "num_drafts": int(round(d)),
    }


STEP = {"name": "setup", "own": 0}
SAMPLES = []
stop = threading.Event()


def sampler():
    while not stop.is_set():
        try:
            txt = metrics_text()
            SAMPLES.append((
                time.time(), STEP["name"], STEP["own"],
                metric_sum(txt, "vllm:num_requests_running"),
                metric_sum(txt, "vllm:num_requests_waiting"),
            ))
        except Exception:  # noqa: BLE001
            pass
        stop.wait(1)


threading.Thread(target=sampler, daemon=True).start()


def step(name, own):
    STEP["name"], STEP["own"] = name, own
    print(f"{time.strftime('%H:%M:%S')} {name}", flush=True)


def probe(messages, max_tokens, extra=None, temperature=None):
    """One streamed chat request. TTFT = first answer OR reasoning token; decode over all generated tokens."""
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, **(extra or {})}
    if temperature is not None:
        body["temperature"] = temperature
    content, reasoning = [], []
    req = urllib.request.Request(a.base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=HDR)
    t0 = time.perf_counter(); t_first = t_last = None; usage = {}; finish = None
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    usage = d["usage"]
                for ch in d.get("choices", []):
                    finish = ch.get("finish_reason") or finish
                    delta = ch.get("delta", {})
                    rs = delta.get("reasoning_content") or delta.get("reasoning")
                    if delta.get("content") or rs:
                        now = time.perf_counter(); t_first = t_first or now; t_last = now
                    if delta.get("content"):
                        content.append(delta["content"])
                    if rs:
                        reasoning.append(rs)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:300]}
    t_end = time.perf_counter()
    pt, ct = usage.get("prompt_tokens"), usage.get("completion_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    ttft = (t_first - t0) if t_first else None
    dec = (ct - 1) / (t_last - t_first) if (ct and t_first and t_last and t_last > t_first) else None
    text = "".join(content)
    rtext = "".join(reasoning)
    return {
        "prompt_tokens": pt, "completion_tokens": ct, "cached_tokens": cached,
        "cache_hit_pct": round(100.0 * cached / pt, 1) if (cached is not None and pt) else None,
        "ttft_s": round(ttft, 3) if ttft else None,
        "prefill_tok_s": round(pt / ttft, 1) if (pt and ttft) else None,
        "decode_tok_s": round(dec, 2) if dec else None,
        "e2e_s": round(t_end - t0, 3),
        "throughput_tok_s": round(ct / (t_end - t0), 2) if ct else None,
        "finish_reason": finish, "content": text, "content_chars": len(text),
        "reasoning_chars": len(rtext),
        "full": rtext + "\x00" + text,
        "sha": hashlib.sha256((text + "\x00" + rtext).encode()).hexdigest()[:16],
        "error": None,
    }


def short(r, keep=("prompt_tokens", "completion_tokens", "cached_tokens", "cache_hit_pct", "ttft_s",
                   "prefill_tok_s", "decode_tok_s", "e2e_s", "throughput_tok_s", "finish_reason",
                   "content_chars", "reasoning_chars", "error")):
    return {k: r.get(k) for k in keep}


_FALLBACK_CORPUS = [
    "In distributed systems engineering, latency tail amplification happens when a single user request fans out across dozens of backend shards and waits for the slowest responder before assembling a reply. Hedged requests, bounded retry budgets, and cooperative cancellation prevent cascading overload under transient packet loss or garbage collection pauses.",
    "Modern GPU memory hierarchies balance high-bandwidth device memory against narrower host interconnects. When tensor-parallel workers exchange activations across PCIe links without direct peer-to-peer routing, hardware copy engines operating asynchronously in full-duplex mode sustain substantially higher throughput than fine-grained zero-copy shader stores.",
    "Coastal lighthouses in the nineteenth century transitioned from open coal braziers to precision-ground Fresnel lenses floating on mercury baths. Keepers logged barometric pressure, lamp oil consumption, wick trim intervals, and visibility markers every watch to maintain uninterrupted navigation aids through winter squalls.",
    "Relational query optimizers estimate intermediate cardinalities using column histograms and multi-column correlation sketches. When skewed predicates invalidate independence assumptions, choosing a nested-loop join over a hash join can degrade execution time by orders of magnitude even when index selectivity appears favorable.",
    "Observatory dome restoration requires aligning steel bogie rails, balancing shutter counterweights, and verifying backlash across worm-gear azimuth drives before calibrating optical pointing models against bright reference stars at multiple elevations and ambient temperatures.",
]

_SB16_PATH = Path(a.data) / "throughput_16k.jsonl"
if _SB16_PATH.exists():
    TEXT = [json.loads(l)["messages"][0]["content"] for l in open(_SB16_PATH)]
else:
    TEXT = [p * 4 for p in _FALLBACK_CORPUS]


def ntok(s):
    try:
        return call("/tokenize", {"model": MODEL, "prompt": s}, timeout=600)["count"]
    except Exception:
        return max(1, len(s) // 4)


def doc_parts(target, rnd):
    parts, have = [], 0
    while have < target:
        p = rnd.choice(TEXT)
        parts.append(p); have += ntok(p)
    return parts


def fit(build, parts, target):
    s = build(parts)
    while ntok(s) > target * 1.01 and parts:
        parts[-1] = parts[-1][: int(len(parts[-1]) * 0.8)]
        s = build(parts)
    return s


def long_prompt(target, seed):
    rnd = random.Random(seed)
    head = f"Session {rnd.getrandbits(64):016x}. Read the documents below.\n\n"
    tail = "\n\nSummarize the main points of the documents above in a few paragraphs."
    return fit(lambda ps: head + "\n\n".join(ps) + tail, doc_parts(target - 60, rnd), target)


def matrix_prompt(target, seed):
    """~target tokens of real text with three facts at head, middle and tail."""
    rnd = random.Random(seed)
    names = rnd.sample(["Juniper", "Halcyon", "Meridian", "Basalt", "Kestrel", "Tamarind", "Cobalt", "Larkspur"], 3)
    facts = [(n, "".join(rnd.choices(string.digits, k=6))) for n in names]
    lines = [f"Catalogue note: the archive reference number for project {n} is {c}." for n, c in facts]
    head = f"Session {rnd.getrandbits(64):016x}. The documents below come from a shared archive.\n\n"
    ask = ("\n\nQuestion: what are the archive reference numbers for projects "
           f"{names[0]}, {names[1]} and {names[2]}? Reply concisely with one line per project "
           "('Project: reference number') followed by a brief 2-sentence summary. Do not do extended analysis.")

    def build(ps):
        m = len(ps) // 2
        body = [lines[0]] + ps[:m] + [lines[1]] + ps[m:] + [lines[2]]
        return head + "\n\n".join(body) + ask
    return fit(build, doc_parts(target - 200, rnd), target), facts


def make_red_blue_png():
    w, h = 64, 64
    raw = bytearray()
    for _ in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend((220, 20, 20) if x < w // 2 else (20, 60, 220))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")


summary = {"schema_version": 2, "model": MODEL, "max_model_len": MAXLEN, "base_url": a.base,
           "snapshot": a.tokenizer, "smoke": SM, "start": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
U = lambda s: [{"role": "user", "content": s}]

# Auto-detect whether endpoint accepts chat_template_kwargs={"reasoning_effort": ...}
_r_probe = probe(U("Say ok."), 8, NOTHINK, temperature=0)
if _r_probe.get("error"):
    NOTHINK = {}
    LOWTHINK = {}

# 1. warm-up
step("warm-up", 1)
for i in range(2):
    probe(U(long_prompt(2048 if SM else 10240, 1000 + i + int(time.time()))), 64)
probe(U("Say hello in five words."), 64)

# 2. chat-speed headline (preserved from v1 for apples-to-apples continuity)
step("chat-speed headline", 1)
topics = ["the history of lighthouses", "how bread rises", "why the sky is blue", "the rules of chess", "how tides work"]
before = spec_counters()
shorts = [probe(U(f"Write about {t} in about 300 words. Session {random.getrandbits(32):08x}."), 512) for t in topics[:1 if SM else 3]]
spec_short = acceptance(before, spec_counters())
k10 = [probe(U(long_prompt(2048 if SM else 10240, 3000 + i + int(time.time()))), 128) for i in range(1 if SM else 2)]
ok_s = [r for r in shorts if not r.get("error")]
ok_k = [r for r in k10 if not r.get("error")]
summary["headline"] = {
    "short": [short(r) for r in shorts], "long10k": [short(r) for r in k10], "spec_short": spec_short,
    "decode_mean_tok_s": round(statistics.mean(r["decode_tok_s"] for r in ok_s if r["decode_tok_s"]), 2) if ok_s else None,
    "ttft_median_s": round(statistics.median(r["ttft_s"] for r in ok_s if r["ttft_s"]), 3) if ok_s else None,
    "k10_ttft_median_s": round(statistics.median(r["ttft_s"] for r in ok_k if r["ttft_s"]), 3) if ok_k else None,
    "k10_prefill_median_tok_s": round(statistics.median(r["prefill_tok_s"] for r in ok_k if r["prefill_tok_s"]), 1) if ok_k else None,
}

# 2b. 3-archetype decode suite (separates engine ms/step from DSpark acceptance across workloads)
step("archetype decode", 1)
ARCHETYPES = [
    ("code", "Code generation",
     "Write a complete, thread-safe Python LRU cache class with TTL expiration, O(1) get/put using a doubly linked list and dict, type annotations, and 5 pytest unit tests."),
    ("reasoning", "Technical analysis",
     "Compare TCP Reno, CUBIC, and BBR congestion control algorithms in detail: state machine, loss vs pacing signals, bufferbloat behavior, and when each underperforms."),
    ("prose", "Narrative prose",
     "Write a vivid 450-word narrative essay about an engineer restoring a 1960s mechanical observatory dome during a winter storm, focusing on sensory detail."),
]
arch_out = {}
for aid, alabel, aprompt in ARCHETYPES:
    n_rep = 1 if SM else 2
    runs_a = []
    before = spec_counters()
    for rep in range(n_rep):
        salt = f" [run {random.getrandbits(32):08x}]"
        r = probe(U(aprompt + salt), 256 if SM else 1024, LOWTHINK, temperature=0)
        runs_a.append(short(r))
    sp = acceptance(before, spec_counters())
    ok_a = [r for r in runs_a if not r.get("error") and r.get("decode_tok_s")]
    dec_mean = round(statistics.mean(r["decode_tok_s"] for r in ok_a), 2) if ok_a else None
    acc_len = (sp or {}).get("mean_acceptance_length")
    acc_eff = acc_len if acc_len else 1.0
    ms_step = round(1000.0 * acc_eff / dec_mean, 2) if dec_mean else None
    arch_out[aid] = {
        "label": alabel, "decode_tok_s": dec_mean, "ms_per_step": ms_step,
        "ttft_s": round(statistics.median(r["ttft_s"] for r in ok_a if r.get("ttft_s")), 3) if ok_a else None,
        "spec": sp, "runs": runs_a,
    }
summary["archetypes"] = arch_out

# 3. SPEED-Bench via vllm bench serve (optional if --no-speedbench or dataset absent)
_have_sb_data = (Path(a.data) / "throughput_1k.jsonl").exists() and (Path(a.data) / "throughput_16k.jsonl").exists()
if not a.no_speedbench and _have_sb_data:
    for tag, subset, conc, n in [("1k_c1", "throughput_1k", 1, 16), ("1k_c2", "throughput_1k", 2, 16),
                                 ("1k_c4", "throughput_1k", 4, 32), ("16k_c1", "throughput_16k", 1, 8)]:
        n = 2 if SM else n
        step(f"SPEED-Bench {tag}", conc)
        before = spec_counters()
        cmd = CLIENT + ["vllm", "bench", "serve", "--backend", "openai-chat", "--endpoint", "/v1/chat/completions",
                        "--base-url", a.base, "--model", MODEL, "--tokenizer", a.tokenizer, "--trust-remote-code",
                        "--dataset-name", "speed_bench", "--dataset-path", "/work/data/speedbench-data",
                        "--speed-bench-dataset-subset", subset, "--speed-bench-output-len", "1024",
                        "--max-concurrency", str(conc), "--num-prompts", str(n), "--seed", "0",
                        "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
                        "--extra-body", json.dumps({"cache_salt": f"honest-bench-{OUT.name}-{tag}"}),
                        "--save-result", "--result-dir", "/work/out/bench", "--result-filename", f"{tag}.json"]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        after = spec_counters()
        (OUT / "bench" / f"{tag}.log").write_text(r.stdout + "\n" + r.stderr)
        res = {}
        rj = OUT / "bench" / f"{tag}.json"
        if r.returncode == 0 and rj.exists():
            d = json.loads(rj.read_text())
            for k in ("completed", "failed", "output_throughput", "total_token_throughput", "mean_ttft_ms",
                      "median_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "median_tpot_ms", "mean_itl_ms", "request_throughput"):
                if k in d:
                    res[k] = d[k]
            if res.get("mean_tpot_ms"):
                res["per_stream_decode_tok_s"] = round(1000 / res["mean_tpot_ms"], 2)
        res["spec"] = acceptance(before, after)
        if res.get("per_stream_decode_tok_s"):
            acc_eff = (res.get("spec") or {}).get("mean_acceptance_length") or 1.0
            res["ms_per_step"] = round(1000.0 * acc_eff / res["per_stream_decode_tok_s"], 2)
        res["wall_s"] = round(time.time() - t0, 1)
        res["exit"] = r.returncode
        summary[tag] = res
else:
    print("SPEED-Bench skipped (--no-speedbench or dataset not prepared; run prepare_data.py --speedbench)", flush=True)

# 4. context-size matrix: 16K up to endpoint's window
cap = MAXLEN - 16384
sizes = []
for k, runs in [(16, 3), (32, 3), (64, 2), (128, 2), (256, 2), (512, 1), (1024, 1)]:
    t = k * 1024
    if t <= cap:
        sizes.append((f"{k}K" if k < 1024 else "1M", t, runs))
    else:
        if not sizes or sizes[-1][1] < cap:
            sizes.append((f"{cap // 1024}K", cap, runs))
        break
if SM:
    sizes = [(l, t, 1) for l, t, _ in sizes[:2]]
summary["matrix"] = []


def same_prefix(x, y):
    n = 0
    for c1, c2 in zip(x, y):
        if c1 != c2:
            break
        n += 1
    return n


for label, target, runs in sizes:
    step(f"matrix {label}", 1)
    cell = {"label": label, "target_tokens": target, "runs": []}
    before = spec_counters()
    for i in range(runs):
        prompt, facts = matrix_prompt(target, 5000 + i + int(time.time()))
        msgs = U(prompt)
        cold = probe(msgs, 6144, NOTHINK, temperature=0)
        warm = probe(msgs, 6144, NOTHINK, temperature=0)
        ans_c = cold.get("content") or ""
        ans_w = warm.get("content") or ""
        recall_c = [c in ans_c for _, c in facts]
        recall_w = [c in ans_w for _, c in facts]
        cell["runs"].append({
            "cold": short(cold), "warm": short(warm),
            "recall": recall_c, "answered": bool(ans_c.strip()),
            "warm_recall": recall_w, "warm_answered": bool(ans_w.strip()),
            "answer_head": ans_c[:300],
            "cold_sha": cold.get("sha"), "warm_sha": warm.get("sha"),
            "cache_match": (cold.get("sha") == warm.get("sha")) if not (cold.get("error") or warm.get("error")) else None,
            "same_chars": same_prefix(cold.get("full") or "", warm.get("full") or ""),
            "cold_chars": len(cold.get("full") or ""), "warm_chars": len(warm.get("full") or ""),
        })
    cell["spec"] = acceptance(before, spec_counters())
    summary["matrix"].append(cell)

# 5. agent-turn prefix reuse
step("prefix reuse", 1)
prefix = long_prompt(2000 if SM else 13000, int(time.time())).rsplit("\n\n", 1)[0]
qs = ["In one sentence, what is the first document about?", "List three names or terms that appear above.",
      "What is the overall tone of the documents?"]
r1 = probe(U(prefix + "\n\n" + qs[0]), 48)
mp = {"cold_ttft_s": r1.get("ttft_s"), "prompt_tokens": r1.get("prompt_tokens"), "error": r1.get("error")}
r2 = probe(U(prefix + "\n\n" + qs[1]), 16)
r3 = probe(U(prefix + "\n\n" + qs[2]), 16)
mp["same_prefix_new_message_ttft_s"] = [r2.get("ttft_s"), r3.get("ttft_s")]
mp["same_prefix_cached_pct"] = [r2.get("cache_hit_pct"), r3.get("cache_hit_pct")]
conv = [{"role": "user", "content": prefix + "\n\n" + qs[0]},
        {"role": "assistant", "content": r1.get("content") or "OK."},
        {"role": "user", "content": "Now answer this too: " + qs[1]}]
r4 = probe(conv, 16)
mp["continuation_ttft_s"] = r4.get("ttft_s")
mp["continuation_cached_pct"] = r4.get("cache_hit_pct")
summary["prefix_reuse"] = mp

# 5b. warm long-context 2-stream concurrency (mimics Hermes main + subagent/background overlap)
step("warm 2-stream long ctx", 2)
wc_target = 8192 if SM else min(65536, max(16384, (MAXLEN - 32768) // 2))
wc_prefix = long_prompt(wc_target, 9100 + int(time.time())).rsplit("\n\n", 1)[0]
wc_warm = probe(U(wc_prefix + "\n\nAcknowledge receipt in five words."), 32, NOTHINK, temperature=0)
wc_qs = [
    "Identify five distinct themes or technical modules in the archive above and explain each briefly.",
    "List any notable people, classes, or entities from the archive above and describe their roles.",
]
before = spec_counters()
t0_wc = time.perf_counter()
with ThreadPoolExecutor(2) as ex:
    wc_runs = list(ex.map(lambda q: probe(U(wc_prefix + "\n\n" + q), 128 if SM else 384, LOWTHINK, temperature=0), wc_qs))
wc_wall = round(time.perf_counter() - t0_wc, 3)
wc_spec = acceptance(before, spec_counters())
wc_ok = [r for r in wc_runs if not r.get("error")]
wc_tot_tok = sum((r.get("completion_tokens") or 0) for r in wc_ok)
summary["warm_concurrent"] = {
    "target_tokens": wc_target,
    "prompt_tokens": wc_warm.get("prompt_tokens"),
    "cold_prime_ttft_s": wc_warm.get("ttft_s"),
    "wall_s": wc_wall,
    "aggregate_tok_s": round(wc_tot_tok / wc_wall, 2) if (wc_wall > 0 and wc_tot_tok) else None,
    "per_stream_decode_tok_s": round(statistics.mean(r["decode_tok_s"] for r in wc_ok if r.get("decode_tok_s")), 2) if wc_ok else None,
    "ttft_s": [r.get("ttft_s") for r in wc_runs],
    "cached_pct": [r.get("cache_hit_pct") for r in wc_runs],
    "spec": wc_spec,
    "runs": [short(r) for r in wc_runs],
}

# 6. quality & integrity battery + Hermes agentic probes
step("quality battery", 1)
GOLDENS = [
    ("arith_27x43", "What is 27 times 43? Reply with only the number.", "contains", "1161"),
    ("arith_neg", "Compute (-8) * 13 + 5. Reply with only the number.", "contains", "-99"),
    ("date_feb14", "January 1, 2026 is a Thursday. What day of the week is February 14, 2026? Reply with only the day name.", "contains", "Saturday"),
    ("str_reverse", "Reverse the string 'stressed'. Reply with only the reversed word.", "contains", "desserts"),
    ("count_a", "How many times does the letter 'a' appear in 'banana republic'? Reply with only the number.", "contains", "3"),
    ("logic_syllogism", "All Bloops are Razzies. All Razzies are Lazzies. Are all Bloops definitely Lazzies? Reply with only Yes or No.", "contains", "yes"),
    ("frac_compare", "Which is larger: 7/8 or 8/9? Reply with only the larger fraction.", "regex", r"8\s*/\s*9"),
    ("seq_next", "What number comes next: 2, 3, 5, 8, 12? Reply with only the number.", "contains", "17"),
    ("unit_hours", "How many minutes are in 3.5 hours? Reply with only the number.", "contains", "210"),
    ("echo_exact", "Write exactly this and nothing else: BENCH-OK-42", "equals", "BENCH-OK-42"),
    ("cap_australia", "What is the capital of Australia? Reply with only the city name.", "contains", "canberra"),
    ("bool_logic", "Evaluate: True and not False or False. Reply with only True or False.", "regex", r"\bTrue\b"),
    ("json_ints", "Reply with strict JSON only (no prose, no markdown code fences): a JSON array of the integers 1 through 3.", "json_ints", [1, 2, 3]),
    ("multi_hop", "A train leaves at 9:47 and arrives at 13:15. How many minutes is the trip? Reply with only the number.", "contains", "208"),
]
LABEL = {"frac_compare": "8/9", "bool_logic": "True"}


def check(kind, exp, t):
    if kind == "contains":
        return exp.lower() in t.lower()
    if kind == "regex":
        return bool(re.search(exp, t, re.I))
    if kind == "equals":
        return t.strip().strip('.*"\'').lower() == exp.lower()
    if kind == "json_ints":
        try:
            obj = json.loads(t.strip())
        except (json.JSONDecodeError, TypeError):
            return False
        return isinstance(obj, list) and all(type(x) is int for x in obj) and obj == exp
    return False


q = {"goldens": [], "budget_tokens": 4096}
for gid, prompt, kind, exp in GOLDENS:
    r = probe(U(prompt), 4096, NOTHINK, temperature=0)
    ans = (r.get("content") or "").strip()
    q["goldens"].append({"id": gid, "expected": LABEL.get(gid, str(exp)), "got": ans[:200],
                         "ok": (not r.get("error")) and check(kind, exp, ans),
                         "finish_reason": r.get("finish_reason"), "error": r.get("error"), "sha": r.get("sha")})

FORMAT_PROBE = ("Extract from this sentence: 'Maria Chen paid 4820 dollars to Vendor 7 on March 3.' "
                "Reply with strict JSON only, exactly these keys: name (string), amount (integer), vendor (integer). "
                "No prose, no code fences.")
r = probe(U(FORMAT_PROBE), 4096, NOTHINK, temperature=0)
fa = (r.get("content") or "").strip()
try:
    j = json.loads(fa)
    fok = set(j) == {"name", "amount", "vendor"} and isinstance(j["name"], str) and type(j["amount"]) is int and type(j["vendor"]) is int
except Exception:  # noqa: BLE001
    fok = False
q["format"] = {"ok": fok, "sample": fa[:200]}

LOOP_PROBE = ("Write a 220-word fictional vignette about a lighthouse keeper on the first autumn morning after a storm. "
              "Write at least three full paragraphs with varied sentences.")
r = probe(U(LOOP_PROBE), 4096, LOWTHINK, temperature=0)
toks = (r.get("content") or "").lower().split()
grams = {}
for i in range(max(0, len(toks) - 7)):
    g = " ".join(toks[i:i + 8]); grams[g] = grams.get(g, 0) + 1
max_rep = max(grams.values()) if grams else None
q["loops"] = {"max_repeats": max_rep, "words": len(toks), "ok": (len(toks) >= 100 and (max_rep or 0) < 4)}

DET_PROBE = "Explain photosynthesis in exactly one sentence."
d1, d2 = probe(U(DET_PROBE), 4096, NOTHINK, temperature=0), probe(U(DET_PROBE), 4096, NOTHINK, temperature=0)
q["determinism"] = {"match": d1.get("sha") == d2.get("sha") if not (d1.get("error") or d2.get("error")) else None,
                    "sample": (d1.get("content") or "")[:200]}

# Agentic probes: tool calling roundtrip, parallel tools, JSON schema, optional vision
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get current weather for a city",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
        }, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "Get current local time for a timezone",
        "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}},
]


def chat_sync(msgs, **kw):
    return call("/v1/chat/completions", {"model": MODEL, "messages": msgs, **kw}, timeout=180)


agentic_checks = {}


def acheck(name, fn):
    t0 = time.perf_counter()
    try:
        ok, detail = fn()
        agentic_checks[name] = {"ok": bool(ok), "s": round(time.perf_counter() - t0, 2), "detail": detail}
    except Exception as e:  # noqa: BLE001
        agentic_checks[name] = {"ok": False, "s": round(time.perf_counter() - t0, 2), "error": repr(e)[:200]}


def _t_tool_roundtrip():
    msgs = [{"role": "user", "content": "What's the weather in Istanbul right now in celsius?"}]
    r = chat_sync(msgs, tools=TOOLS, tool_choice="auto", max_tokens=512, temperature=0)
    m = r["choices"][0]["message"]; tc = m.get("tool_calls") or []
    if not tc:
        return False, {"finish": r["choices"][0]["finish_reason"], "content": (m.get("content") or "")[:120]}
    args_ = json.loads(tc[0]["function"]["arguments"])
    ok1 = tc[0]["function"]["name"] == "get_weather" and "istanbul" in args_.get("city", "").lower()
    msgs += [{"role": "assistant", "content": m.get("content") or "", "tool_calls": tc},
             {"role": "tool", "tool_call_id": tc[0]["id"], "content": json.dumps({"temp_c": 18, "sky": "cloudy"})}]
    r2 = chat_sync(msgs, tools=TOOLS, max_tokens=512, temperature=0)
    c2 = r2["choices"][0]["message"].get("content") or ""
    return ok1 and "18" in c2, {"call": tc[0]["function"], "answer": c2.strip()[:120]}


def _t_parallel_tools():
    msgs = [{"role": "user", "content": "Call BOTH tools in parallel: get_weather for Tokyo in celsius AND get_time for Asia/Tokyo."}]
    r = chat_sync(msgs, tools=TOOLS, tool_choice="auto", max_tokens=1024, temperature=0)
    tc = r["choices"][0]["message"].get("tool_calls") or []
    names = {c["function"]["name"] for c in tc}
    return names == {"get_weather", "get_time"} and len(tc) >= 2, {"calls": [c["function"] for c in tc]}


def _t_json_schema():
    schema = {"type": "object", "properties": {
        "name": {"type": "string"}, "year": {"type": "integer"},
        "languages": {"type": "array", "items": {"type": "string"}}
    }, "required": ["name", "year", "languages"], "additionalProperties": False}
    r = chat_sync([{"role": "user", "content": "Describe Python as JSON: name, first release year, and 2 influencing languages."}],
                  max_tokens=1024, temperature=0, **NOTHINK,
                  response_format={"type": "json_schema", "json_schema": {"name": "lang", "schema": schema}})
    c = r["choices"][0]["message"]["content"]; d = json.loads(c)
    return set(d) == {"name", "year", "languages"} and isinstance(d["year"], int), d


def _t_vision():
    b64 = base64.b64encode(make_red_blue_png()).decode()
    r = chat_sync([{"role": "user", "content": [
        {"type": "text", "text": "Which two colors does this image show? Answer in one short sentence."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
    ]}], max_tokens=1024, temperature=0, **NOTHINK)
    c = (r["choices"][0]["message"].get("content") or "").lower()
    return ("red" in c and "blue" in c), c.strip()[:160]


acheck("tool_roundtrip", _t_tool_roundtrip)
acheck("parallel_tools", _t_parallel_tools)
acheck("json_schema", _t_json_schema)
if a.skip_vision:
    agentic_checks["vision_input"] = {"ok": True, "skipped": True, "s": 0.0, "detail": "skipped (--skip-vision)"}
else:
    t0_v = time.perf_counter()
    try:
        vok, vdet = _t_vision()
        agentic_checks["vision_input"] = {"ok": bool(vok), "s": round(time.perf_counter() - t0_v, 2), "detail": vdet}
    except urllib.error.HTTPError as he:
        err_body = ""
        try:
            err_body = he.read().decode(errors="ignore")
        except Exception:
            pass
        if he.code == 400 and any(w in err_body.lower() for w in ("image", "multimodal", "vision", "not supported")):
            agentic_checks["vision_input"] = {"ok": True, "skipped": True, "s": round(time.perf_counter() - t0_v, 2), "detail": "skipped (text-only model)"}
        else:
            agentic_checks["vision_input"] = {"ok": False, "s": round(time.perf_counter() - t0_v, 2), "error": f"HTTP {he.code}: {err_body[:160]}"}
    except Exception as e:  # noqa: BLE001
        agentic_checks["vision_input"] = {"ok": False, "s": round(time.perf_counter() - t0_v, 2), "error": repr(e)[:200]}

q["agentic"] = agentic_checks
summary["quality"] = q

stop.set(); time.sleep(1.2)
with open(OUT / "requests-running.csv", "w") as f:
    f.write("time,step,own_concurrency,running,waiting\n")
    for s in SAMPLES:
        f.write(",".join("" if x is None else str(x) for x in s) + "\n")
other = {}
for _, name, own, run, wait in SAMPLES:
    o = other.setdefault(name, {"own_concurrency": own, "max_running": 0, "max_waiting": 0, "seconds": 0, "seconds_above_own": 0})
    o["seconds"] += 1
    o["max_running"] = max(o["max_running"], run or 0)
    o["max_waiting"] = max(o["max_waiting"], wait or 0)
    o["seconds_above_own"] += 1 if (run or 0) > own else 0
summary["server_load"] = other
summary["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print("done", flush=True)
