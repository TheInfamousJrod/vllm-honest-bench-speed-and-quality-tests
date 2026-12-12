#!/usr/bin/env python3
"""Text report for one honest-bench.sh run folder. usage: report.py RUN_DIR"""
import argparse, collections, csv, json, re, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--check", action="store_true", help="Exit non-zero if any active quality or eval gate failed")
cli = ap.parse_args()

D = Path(cli.run_dir)
cfg_p = D / "run-config.txt"
cfg = dict(l.rstrip("\n").split("=", 1) for l in open(cfg_p) if "=" in l) if cfg_p.exists() else {}
S = json.loads((D / "summary.json").read_text()) if (D / "summary.json").exists() else {}
W = 58
line = lambda t="": print(f"{t:-^{W}}" if t else "=" * W)
kv = lambda k, v: print(f"{k + ':':<28}{v}")
f1 = lambda x, n=1: "-" if x is None else f"{x:,.{n}f}"

print(f"{' vLLM Honest Bench Report ':=^{W}}")
kv("Run", cfg.get("run_id"))
if cfg.get("smoke") == "1":
    print("SMOKE RUN: tiny sizes, only shows the command works. Do not compare.")
kv("Endpoint", f"{cfg.get('container')}  {cfg.get('base_url')}  (served as {S.get('model', '?')})")
snap = cfg.get("snapshot", "")
m = re.search(r"models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{8})", snap)
kv("Model", f"{m.group(1)}/{m.group(2)} @ {m.group(3)}" if m else snap)
kv("Image", cfg.get("image"))
kv("vLLM overlay", cfg.get("vllm_overlay"))
try:
    args = json.loads(cfg.get("serve_args", "[]"))
    keep = ("--tensor-parallel-size", "--max-model-len", "--max-num-seqs", "--max-num-batched-tokens",
            "--gpu-memory-utilization", "--dtype", "--prefix-cache-retention-interval")
    parts = [f"{x[2:]} {args[i + 1]}" for i, x in enumerate(args) if x in keep and i + 1 < len(args)]
    parts += [x[2:] for x in args if x.startswith("--speculative-config") or x.startswith("--compilation-config")
              or x in ("--enable-prefix-caching", "--enable-batch-sharded-sampling", "--no-async-scheduling")]
    kv("Serving args", parts[0] if parts else "-")
    for p in parts[1:]:
        print(" " * 28 + p)
except Exception:  # noqa: BLE001
    pass
try:
    senv = json.loads(cfg.get("serve_env", "[]"))
    if senv:
        kv("Tuning env", ", ".join(senv))
except Exception:  # noqa: BLE001
    pass
kv("GPU KV cache", cfg.get("kv_cache_line", "-").replace("GPU KV cache size: ", "") or "-")
kv("Cards", cfg.get("cards"))
kv("Started / ended", f"{cfg.get('started')} / {cfg.get('ended')}")

line(" Other traffic on the server ")
load = S.get("server_load", {})
busy = {k: v for k, v in load.items() if v["seconds_above_own"]}
if not load:
    print("not recorded")
elif not busy:
    print("CLEAN: requests running never exceeded benchmark concurrency.")
else:
    print("CONTENDED in:", ", ".join(f"{k} ({v['seconds_above_own']}/{v['seconds']}s)" for k, v in busy.items()))

H = S.get("headline") or {}
line(" Chat-speed headline ")
kv("Short decode (mean)", f"{f1(H.get('decode_mean_tok_s'), 2)} tok/s")
kv("Short TTFT (median)", f"{f1(H.get('ttft_median_s'), 3)} s")
kv("10K TTFT / prefill", f"{f1(H.get('k10_ttft_median_s'), 2)} s / {f1(H.get('k10_prefill_median_tok_s'))} tok/s")

ARCH = S.get("archetypes") or {}
if ARCH:
    line(" Decode by workload archetype (effort=low, temp=0) ")
    for aid in ("code", "reasoning", "prose"):
        if aid in ARCH:
            a_ = ARCH[aid]
            sp = a_.get("spec") or {}
            kv(a_.get("label", aid),
               f"{f1(a_.get('decode_tok_s'), 1)} tok/s · {f1(a_.get('ms_per_step'), 2)} ms/step · acc {f1(sp.get('mean_acceptance_length'), 2)}")

line(" SPEED-Bench (vllm bench serve) ")
tags = [("1k_c1", "1k x1"), ("1k_c2", "1k x2"), ("1k_c4", "1k x4"), ("16k_c1", "16k x1")]
print(f"{'':<22}" + "".join(f"{t:>9}" for _, t in tags))
def row(label, fn):
    print(f"{label:<22}" + "".join(f"{fn(S.get(k) or {}):>9}" for k, _ in tags))
row("Requests ok/failed", lambda r: f"{r.get('completed', '-')}/{r.get('failed', '-')}" if r.get("exit") == 0 else f"exit {r.get('exit')}")
row("Output tok/s", lambda r: f1(r.get("output_throughput")))
row("Median TTFT (ms)", lambda r: f1(r.get("median_ttft_ms"), 0))
row("Mean TPOT (ms)", lambda r: f1(r.get("mean_tpot_ms"), 2))
row("Decode/stream tok/s", lambda r: f1(r.get("per_stream_decode_tok_s")))
row("Accept length", lambda r: f1((r.get("spec") or {}).get("mean_acceptance_length"), 2))
row("Step time (ms/step)", lambda r: f1(r.get("ms_per_step"), 2))

line(" Context-size matrix (cold / warm) ")
for c in S.get("matrix") or []:
    rs = c.get("runs") or []
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    g = lambda w, k: [r[w][k] for r in rs if r[w].get(k) is not None]
    rec = (sum(sum(r["recall"]) for r in rs if r.get("answered", True)), sum(len(r["recall"]) for r in rs if r.get("answered", True)))
    wrec = (sum(sum(r["warm_recall"]) for r in rs if "warm_recall" in r and r.get("warm_answered", True)),
            sum(len(r["warm_recall"]) for r in rs if "warm_recall" in r and r.get("warm_answered", True)))
    na = sum(1 for r in rs if r.get("answered") is False)
    print(f"{c['label']:>6}: TTFT {f1(med(g('cold', 'ttft_s')), 2)} / {f1(med(g('warm', 'ttft_s')), 3)} s, "
          f"prefill {f1(med(g('cold', 'prefill_tok_s')), 0)} tok/s, decode {f1(med(g('cold', 'decode_tok_s')))} tok/s")
    wstr = f", warm recall {wrec[0]}/{wrec[1]}" if wrec[1] else ""
    print(f"        cold recall {rec[0]}/{rec[1]}{f' ({na} no ans)' if na else ''}{wstr}, accept {f1((c.get('spec') or {}).get('mean_acceptance_length'), 2)}")

line(" Agent-turn prefix reuse & warm concurrency ")
p = S.get("prefix_reuse") or {}
kv("Prompt tokens", f1(p.get("prompt_tokens"), 0))
kv("Cold first turn TTFT", f"{f1(p.get('cold_ttft_s'), 3)} s")
kv("Same prefix new msg", ", ".join(f1(x, 3) + " s" for x in p.get("same_prefix_new_message_ttft_s") or []) or "-")
kv("Continuation TTFT", f"{f1(p.get('continuation_ttft_s'), 3)} s")
wc = S.get("warm_concurrent") or {}
if wc:
    kv("Warm 2-stream long ctx",
       f"{f1(wc.get('prompt_tokens'), 0)} tok · agg {f1(wc.get('aggregate_tok_s'), 1)} tok/s · "
       f"per-stream {f1(wc.get('per_stream_decode_tok_s'), 1)} tok/s · TTFT {[f1(x, 3) for x in wc.get('ttft_s') or []]}")

Q = S.get("quality") or {}
line(" Quality, agentic & accuracy gates ")
gate_failures = []
if not S:
    gate_failures.append("missing summary.json")

gd = Q.get("goldens") or []
gd_ok = sum(1 for x in gd if x.get("ok"))
kv("Golden answers", f"{gd_ok}/{len(gd)}")
if gd and gd_ok != len(gd):
    gate_failures.append(f"goldens {gd_ok}/{len(gd)}")

fmt_ok = (Q.get("format") or {}).get("ok", True) if S else False
kv("Format integrity", "pass" if fmt_ok else "FAIL")
if S and Q.get("format") is not None and not fmt_ok:
    gate_failures.append("format FAIL")

lp = Q.get("loops") or {}
loop_ok = lp.get("ok", (lp.get("max_repeats") or 0) < 4) if S else False
kv("Repetition census", f"max {lp.get('max_repeats')}x ({lp.get('words')} words, {'pass' if loop_ok else 'FAIL'})")
if S and Q.get("loops") is not None and not loop_ok:
    gate_failures.append("loops FAIL")

ag = Q.get("agentic") or Q.get("hermes") or {}
if ag:
    asum = ", ".join(f"{k}={'SKIP' if v.get('skipped') else ('PASS' if v.get('ok') else 'FAIL')}" for k, v in ag.items())
    kv("Agentic checks", asum)
    ag_active = {k: v for k, v in ag.items() if not v.get("skipped")}
    ag_ok = sum(1 for v in ag_active.values() if v.get("ok"))
    if ag_active and ag_ok != len(ag_active):
        gate_failures.append(f"agentic {ag_ok}/{len(ag_active)}")

rc_ok = rc_tot = wrc_ok = wrc_tot = na_tot = wna_tot = mat_errs = 0
for c in S.get("matrix") or []:
    for r in c.get("runs") or []:
        if r.get("answered", True):
            rc_ok += sum(r.get("recall") or [])
            rc_tot += len(r.get("recall") or [])
        else:
            na_tot += 1
        if "warm_recall" in r:
            if r.get("warm_answered", True):
                wrc_ok += sum(r.get("warm_recall") or [])
                wrc_tot += len(r.get("warm_recall") or [])
            else:
                wna_tot += 1
        if (r.get("cold") or {}).get("error") or (r.get("warm") or {}).get("error"):
            mat_errs += 1
if rc_ok != rc_tot:
    gate_failures.append(f"cold recall {rc_ok}/{rc_tot}")
if wrc_tot and wrc_ok != wrc_tot:
    gate_failures.append(f"warm recall {wrc_ok}/{wrc_tot}")
if na_tot or wna_tot:
    gate_failures.append(f"no-answer {na_tot + wna_tot}")
if mat_errs:
    gate_failures.append(f"matrix errors {mat_errs}")

for k, _ in tags:
    sb = S.get(k) or {}
    if sb and (sb.get("failed") or sb.get("exit", 0) != 0):
        gate_failures.append(f"speedbench {k}")
req_errs = (
    any(r.get("error") for r in (H.get("short") or []) + (H.get("long10k") or []))
    or any(r.get("error") for a_ in ARCH.values() for r in (a_.get("runs") or []))
    or bool(p.get("error"))
    or any(r.get("error") for r in (wc.get("runs") or []))
)
if req_errs:
    gate_failures.append("request errors")

mm_f = D / "mmlu" / "mmlu.json"
if mm_f.exists():
    try:
        ms = json.loads(mm_f.read_text()).get("summary")
    except Exception:  # noqa: BLE001
        ms = None
    if isinstance(ms, dict):
        m_n = int(ms.get("n") or 0)
        m_err = int(ms.get("errors") or 0)
        m_nolet = int(ms.get("no_letter") or 0)
        m_ok = m_n > 0 and m_err == 0 and m_nolet < m_n
        extra_m = f", no-letter {m_nolet}" if m_nolet else ""
        kv("MMLU letter-logit", f"{(ms.get('accuracy') or 0)*100:.2f}% ({ms.get('correct', 0)}/{m_n}, err {m_err}{extra_m}, {'pass' if m_ok else 'FAIL'})")
        if not m_ok:
            gate_failures.append(f"MMLU err={m_err} n={m_n}" + (f" no_letter={m_nolet}" if m_nolet >= m_n and m_n > 0 else ""))
    else:
        kv("MMLU letter-logit", "FAIL (invalid mmlu.json)")
        gate_failures.append("MMLU invalid json")

g = D / "gsm8k" / "gsm8k-chat.log"
if g.exists():
    gt = g.read_text()
    got = [l.strip() for l in gt.splitlines() if re.search(r"Accuracy|Invalid", l)]
    m_acc = re.search(r"Accuracy:\s*([0-9.]+)", gt)
    m_inv = re.search(r"Invalid responses:\s*([0-9.]+)", gt)
    gsm_acc = float(m_acc.group(1)) * 100 if m_acc else None
    gsm_inv = float(m_inv.group(1)) * 100 if m_inv else None
    gsm_ok = gsm_acc is not None and (gsm_inv is None or gsm_inv <= 5.0)
    kv("GSM8K chat", ((" · ".join(got)) + f" ({'pass' if gsm_ok else 'FAIL'})") if got else "FAIL (no accuracy in log)")
    if not gsm_ok:
        gate_failures.append("GSM8K missing accuracy" if gsm_acc is None else f"GSM8K invalid {gsm_inv:.1f}%")

nd = D / "needle" / "grid.json"
if nd.exists():
    cells = json.loads(nd.read_text()); cells = cells if isinstance(cells, list) else cells.get("cells", cells)
    by = collections.defaultdict(lambda: [0, 0])
    for c in cells:
        by[c["context_length"]][0] += c["correct"]; by[c["context_length"]][1] += c["completed"]
    kv("Needle grid", f"{sum(v[0] for v in by.values()):g}/{sum(v[1] for v in by.values())}")
kv("Quality gate", "PASS" if not gate_failures else "FAIL (" + "; ".join(gate_failures) + ")")

line(" GPU telemetry (seconds at >=50% util) ")
rows = collections.defaultdict(list)
t = D / "gpu-telemetry.csv"
if t.exists():
    for x in csv.reader(open(t)):
        try:
            ts, i, tc, tm, pw, pl, clk, thr, u = [y.strip() for y in x[:9]]
            rows[int(i)].append((float(tc), tm, float(pw.split()[0]), float(pl.split()[0]), int(clk.split()[0]),
                                 int(thr, 16), int(u.split()[0])))
        except Exception:  # noqa: BLE001
            pass
for i in sorted(rows):
    b = [x for x in rows[i] if x[6] >= 50]
    if not b:
        print(f"card {i}: never above 50% util"); continue
    thr = sum(1 for x in b if x[5] & 0x4) / len(b)
    print(f"card {i}: {len(b)}s busy, {sum(x[2] for x in b)/len(b):.0f}/{max(x[2] for x in b):.0f}/{b[0][3]:.0f}W, "
          f"pwr-thr {thr:.0%}, SM {sum(x[4] for x in b)/len(b):.0f} MHz, max {max(x[0] for x in b):.0f} C")
line()
print(f"Files: {D}")
if cli.check and gate_failures:
    raise SystemExit(1)
