#!/usr/bin/env python3
"""Self-contained editorial HTML report (no CDN) for one honest-bench.sh run folder.

usage: report_html.py RUN_DIR [--baseline BASELINE_DIR] > report.html

Features:
- Shareable Top-Line Executive Summary card (hero KPIs, delta chips vs baseline, quality pills,
  one-click Copy Markdown / Copy Text / Print-PDF / Light-Dark toggle)
- Deep-dive sections: Workload Archetypes & ms/step, SPEED-Bench Concurrency, Context-Size Matrix,
  Agent Prefix Reuse & Warm 2-Stream Concurrency, Quality & Agentic Gates + MMLU/GSM8K/Needle,
  Baseline Delta Comparison, GPU & Host Telemetry SVG timelines, Serving Configuration.
"""
import argparse, collections, csv, datetime, html, json, re, statistics, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--baseline", default=None, help="Explicit baseline run directory to compare against")
ap.add_argument("--check", action="store_true", help="Exit non-zero if any active quality or eval gate failed")
cli = ap.parse_args()

D = Path(cli.run_dir)
kvf = lambda p: dict(l.rstrip("\n").split("=", 1) for l in open(p) if "=" in l) if p.exists() else {}
cfg, host = kvf(D / "run-config.txt"), kvf(D / "host.txt")
S = json.loads((D / "summary.json").read_text()) if (D / "summary.json").exists() else {}
TAGS = [("1k_c1", "1K · ×1"), ("1k_c2", "1K · ×2"), ("1k_c4", "1K · ×4"), ("16k_c1", "16K · ×1")]
B = {t: (json.loads((D / "bench" / f"{t}.json").read_text()) if (D / "bench" / f"{t}.json").exists() else {}) for t, _ in TAGS}
e = lambda s: html.escape(str(s))
PALETTE = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185", "#f472b6", "#94a3b8", "#22d3ee"]
med = lambda xs: statistics.median(xs) if xs else None
mean = lambda xs: statistics.mean(xs) if xs else None


def num(x, n=1, unit=""):
    if x is None or x == "":
        return "—"
    return f"{x:,.{n}f}{(' ' + unit) if unit else ''}"


def pct_delta(now, base, higher_better=True):
    if now is None or base is None or not base:
        return None, ""
    ch = (now - base) / base * 100.0
    if abs(ch) < 0.05:
        return 0.0, '<span class="dchip flat">0.0%</span>'
    good = (ch >= 0) == higher_better
    arrow = "▲" if ch > 0 else "▼"
    cls = "up" if good else "down"
    return ch, f'<span class="dchip {cls}">{arrow} {ch:+.1f}%</span>'


def chart_bars(title, groups, series, unit="", fmt="{:,.0f}", subtitle=""):
    vals = [v for _, vs in series for v in vs if v is not None]
    if not vals:
        return ""
    W, H, l, r, top, base = 560, 248, 46, 14, 38, 206
    mx = max(vals) or 1
    mx *= 1.12
    slot = (W - l - r) / max(1, len(groups))
    bw = min(54 if len(series) == 1 else 24, slot * 0.78 / len(series))
    o = [f'<div class="chart-card"><div class="chart-head"><h3>{e(title)}</h3>'
         + (f'<span class="chart-sub">{e(subtitle)}</span>' if subtitle else '')
         + f'</div><svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{e(title)}">']
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = base - (base - top) * frac
        o.append(f'<line x1="{l}" y1="{y:.1f}" x2="{W - r}" y2="{y:.1f}" class="gridline"/>')
        if frac in (0.0, 0.5, 1.0):
            o.append(f'<text x="{l - 6}" y="{y + 3.5:.1f}" class="ax" text-anchor="end">{mx * frac:,.0f}</text>')
    if len(series) > 1:
        lx = l
        for si, (name, _) in enumerate(series):
            col = PALETTE[si % len(PALETTE)]
            o.append(f'<rect x="{lx}" y="10" width="9" height="9" rx="2.5" fill="{col}"/>'
                     f'<text x="{lx + 13}" y="18" class="leg">{e(name)}</text>')
            lx += 24 + 6.2 * len(name)
    for gi, g in enumerate(groups):
        x0 = l + slot * gi + (slot - bw * len(series)) / 2
        for si, (name, vs) in enumerate(series):
            v = vs[gi] if gi < len(vs) else None
            if v is None:
                continue
            h = max(2.5, (base - top) * v / mx)
            x = x0 + si * bw
            col = PALETTE[si % len(PALETTE)]
            o.append(f'<rect x="{x:.1f}" y="{base - h:.1f}" width="{bw - 3:.1f}" height="{h:.1f}" rx="4" fill="{col}" opacity="0.92">'
                     f'<title>{e(g)} · {e(name)}: {e(fmt.format(v))} {e(unit)}</title></rect>')
            if len(series) <= 2:
                o.append(f'<text x="{x + (bw - 3) / 2:.1f}" y="{base - h - 5:.1f}" class="val" text-anchor="middle">{e(fmt.format(v))}</text>')
        o.append(f'<text x="{l + slot * gi + slot / 2:.1f}" y="{base + 18}" class="axb" text-anchor="middle">{e(g)}</text>')
    if unit:
        o.append(f'<text x="{l - 6}" y="{top - 10}" class="ax" text-anchor="end">{e(unit)}</text>')
    o.append("</svg></div>")
    return "".join(o)


def chart_lines(title, series, unit, ymin=None, ymax=None, caps=None):
    pts = [p for _, s in series for p in s if p[1] is not None]
    if not pts:
        return ""
    W, H, l, r, top, base = 560, 242, 48, 14, 34, 202
    t0, t1 = min(p[0] for p in pts), max(p[0] for p in pts)
    lo = ymin if ymin is not None else min(p[1] for p in pts)
    hi = ymax if ymax is not None else max(p[1] for p in pts)
    hi = hi if hi > lo else lo + 1
    X = lambda t: l + (W - l - r) * (t - t0) / max(1, t1 - t0)
    Y = lambda v: base - (base - top) * (v - lo) / (hi - lo)
    o = [f'<div class="chart-card"><div class="chart-head"><h3>{e(title)}</h3></div>'
         f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{e(title)}">']
    for frac in (0.0, 0.5, 1.0):
        v = lo + (hi - lo) * frac
        o.append(f'<line x1="{l}" y1="{Y(v):.1f}" x2="{W - r}" y2="{Y(v):.1f}" class="gridline"/>'
                 f'<text x="{l - 6}" y="{Y(v) + 3.5:.1f}" class="ax" text-anchor="end">{v:,.0f}</text>')
    for c in caps or []:
        o.append(f'<line x1="{l}" y1="{Y(c):.1f}" x2="{W - r}" y2="{Y(c):.1f}" stroke="#fb7185" stroke-dasharray="5 4" stroke-width="1.2" opacity=".75"/>')
    lx = l
    for si, (name, s) in enumerate(series):
        s = [p for p in s if p[1] is not None]
        col = PALETTE[si % len(PALETTE)]
        if s:
            # Downsample if huge (>300 pts) for crisp fast SVG
            step_n = max(1, len(s) // 300)
            sd = s[::step_n] + ([s[-1]] if s[-1] != s[::step_n][-1] else [])
            o.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.6" stroke-linejoin="round" points="'
                     + " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in sd) + '"/>')
        o.append(f'<rect x="{lx}" y="9" width="9" height="9" rx="2.5" fill="{col}"/>'
                 f'<text x="{lx + 13}" y="17" class="leg">{e(name)}</text>')
        lx += 24 + 6.2 * len(name)
    o.append(f'<text x="{l}" y="{base + 18}" class="ax">0 s</text>'
             f'<text x="{W - r}" y="{base + 18}" class="ax" text-anchor="end">{t1 - t0:,.0f} s</text>')
    if unit:
        o.append(f'<text x="{l - 6}" y="{top - 10}" class="ax" text-anchor="end">{e(unit)}</text>')
    o.append("</svg></div>")
    return "".join(o)


# ---------- parse run data ----------
snap = cfg.get("snapshot", "")
mm = re.search(r"models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{8})", snap)
model = f"{mm.group(1)}/{mm.group(2)}" if mm else snap
model_rev = mm.group(3) if mm else ""
args = json.loads(cfg.get("serve_args", "[]") or "[]")
serve_env = json.loads(cfg.get("serve_env", "[]") or "[]")
aval = lambda f: args[args.index(f) + 1] if (f in args and args.index(f) + 1 < len(args)) else None
spec_cfg = {}
for i, x in enumerate(args):
    if x.startswith("--speculative-config."):
        k, v = x.split("=", 1) if "=" in x else (x, args[i + 1] if i + 1 < len(args) else "")
        spec_cfg[k.split(".")[-1]] = v
    elif x == "--speculative-config" and i + 1 < len(args):
        try:
            spec_cfg.update(json.loads(args[i + 1]))
        except Exception:
            pass

H_ = S.get("headline") or {}
ARCH = S.get("archetypes") or {}
M = S.get("matrix") or []
Q = S.get("quality") or {}
pr = S.get("prefix_reuse") or {}
wc = S.get("warm_concurrent") or {}
load = S.get("server_load") or {}
contended = {k: v for k, v in load.items() if v.get("seconds_above_own")}


def cellstats(c):
    runs = c.get("runs") or []
    cold = [r["cold"] for r in runs if not r["cold"].get("error")]
    warm = [r["warm"] for r in runs if not r["warm"].get("error")]
    g = lambda xs, k: [x[k] for x in xs if x.get(k) is not None]
    dec_val = mean(g(cold, "decode_tok_s") + g(warm, "decode_tok_s"))
    acc_len = (c.get("spec") or {}).get("mean_acceptance_length")
    ms_step = round(1000.0 * (acc_len or 1.0) / dec_val, 2) if dec_val else None
    wrec_ok = sum(sum(r["warm_recall"]) for r in runs if "warm_recall" in r and r.get("warm_answered", True))
    wrec_tot = sum(len(r["warm_recall"]) for r in runs if "warm_recall" in r and r.get("warm_answered", True))
    return {
        "decode": dec_val, "ms_step": ms_step,
        "thr_cold": med(g(cold, "throughput_tok_s")), "thr_warm": med(g(warm, "throughput_tok_s")),
        "pre_cold": med(g(cold, "prefill_tok_s")), "pre_warm": med(g(warm, "prefill_tok_s")),
        "ttft_cold": med(g(cold, "ttft_s")), "ttft_warm": med(g(warm, "ttft_s")),
        "e2e_cold": med(g(cold, "e2e_s")), "e2e_warm": med(g(warm, "e2e_s")),
        "e2e_max": max(g(cold, "e2e_s") + g(warm, "e2e_s"), default=None),
        "tokens": med(g(cold, "prompt_tokens")), "out_tokens": med(g(cold, "completion_tokens")),
        "cached_pct": med(g(warm, "cache_hit_pct")),
        "acc": acc_len, "acc_rate": (c.get("spec") or {}).get("per_token_accept_rate"),
        "recall": (sum(sum(r["recall"]) for r in runs if r.get("answered", True)),
                   sum(len(r["recall"]) for r in runs if r.get("answered", True))),
        "warm_recall": (wrec_ok, wrec_tot) if wrec_tot else None,
        "noans": sum(1 for r in runs if r.get("answered") is False),
        "warm_noans": sum(1 for r in runs if r.get("warm_answered") is False),
        "cache": (sum(1 for r in runs if r.get("cache_match")), sum(1 for r in runs if r.get("cache_match") is not None)),
        "errors": sum(1 for r in runs if r["cold"].get("error") or r["warm"].get("error")),
        "n": len(runs),
    }


MS = [(c["label"], cellstats(c)) for c in M]
MS_MAP = dict(MS)


def parse_gsm8k(run_dir):
    gf = run_dir / "gsm8k" / "gsm8k-chat.log"
    if not gf.exists():
        return None, None
    t = gf.read_text()
    m1 = re.search(r"Accuracy:\s*([0-9.]+)", t)
    m2 = re.search(r"Invalid responses:\s*([0-9.]+)", t)
    return (float(m1.group(1)) * 100 if m1 else None), (float(m2.group(1)) * 100 if m2 else None)


def parse_mmlu(run_dir):
    mf = run_dir / "mmlu" / "mmlu.json"
    if not mf.exists():
        return None
    try:
        return json.loads(mf.read_text())
    except Exception:
        return None


gsm_present = (D / "gsm8k" / "gsm8k-chat.log").exists()
gsm, gsm_invalid = parse_gsm8k(D)
gsm_ok = (not gsm_present) or (gsm is not None and (gsm_invalid is None or gsm_invalid <= 5.0))

mmlu_present = (D / "mmlu" / "mmlu.json").exists()
mmlu_data = parse_mmlu(D)
_ms_raw = (mmlu_data or {}).get("summary")
mmlu_sum = _ms_raw if isinstance(_ms_raw, dict) else None
mmlu_n = int(mmlu_sum.get("n") or 0) if mmlu_sum else 0
mmlu_errs = int(mmlu_sum.get("errors") or 0) if mmlu_sum else 0
mmlu_nolet = int(mmlu_sum.get("no_letter") or 0) if mmlu_sum else 0
mmlu_ok = (not mmlu_present) or (mmlu_sum is not None and mmlu_n > 0 and mmlu_errs == 0 and mmlu_nolet < mmlu_n)

needle = None
nd = D / "needle" / "grid.json"
if nd.exists():
    cells = json.loads(nd.read_text()); cells = cells if isinstance(cells, list) else cells.get("cells", cells)
    needle = collections.defaultdict(lambda: [0, 0])
    for c in cells:
        needle[c["context_length"]][0] += c["correct"]; needle[c["context_length"]][1] += c["completed"]

# Baseline / previous full run lookup
prev = prevS = prevcfg = None
ep = cfg.get("endpoint", "")
stamp = cfg.get("run_id", "").rsplit("-", 1)[-1]
if cli.baseline:
    bp = Path(cli.baseline)
    if bp.exists() and (bp / "summary.json").exists():
        prev, prevS, prevcfg = bp, json.loads((bp / "summary.json").read_text()), kvf(bp / "run-config.txt")
else:
    for p in sorted(D.parent.glob(f"{ep}-*"), reverse=True):
        pc = kvf(p / "run-config.txt")
        if p == D or pc.get("smoke") == "1" or not (p / "summary.json").exists() or pc.get("run_id", "").rsplit("-", 1)[-1] >= stamp:
            continue
        try:
            ps = json.loads((p / "summary.json").read_text())
        except Exception:
            continue
        if ps.get("headline") or ps.get("matrix"):
            prev, prevS, prevcfg = p, ps, pc
            break

same_cfg = prevcfg is not None and all(prevcfg.get(k) == cfg.get(k) for k in ("serve_args", "serve_env", "image", "snapshot", "vllm_overlay"))
prev_gsm, _ = parse_gsm8k(prev) if prev else (None, None)
prev_mmlu = parse_mmlu(prev) if prev else None
mmlu_agree = None
if mmlu_data and prev_mmlu:
    r1, r2 = mmlu_data.get("results") or [], prev_mmlu.get("results") or []
    n_cmp = min(len(r1), len(r2))
    if n_cmp > 0:
        same_n = sum(1 for a_, b_ in zip(r1[:n_cmp], r2[:n_cmp]) if a_.get("pred") == b_.get("pred"))
        mmlu_agree = (same_n, n_cmp)

# Telemetry
gpu = collections.defaultdict(list)
if (D / "gpu-telemetry.csv").exists():
    for x in csv.reader(open(D / "gpu-telemetry.csv")):
        try:
            ts, i, tc, tm, pw, pl, clk, thr, u = [y.strip() for y in x[:9]]
            tt = datetime.datetime.strptime(ts.split(".")[0], "%Y/%m/%d %H:%M:%S").timestamp()
            gpu[int(i)].append((tt, float(tc), float(pw.split()[0]), float(pl.split()[0]), int(clk.split()[0]), int(thr, 16), int(u.split()[0])))
        except Exception:
            pass
hs = []
if (D / "host-samples.csv").exists():
    for r in csv.DictReader(open(D / "host-samples.csv")):
        try:
            hs.append((float(r["time"]), float(r["cpu_busy_pct"]), float(r["load1"]), float(r["tctl_c"]) if r["tctl_c"] else None))
        except Exception:
            pass
hwrows = []
hw = (D / "hardware-before.txt").read_text() if (D / "hardware-before.txt").exists() else ""
if "[nvidia-smi]" in hw:
    rr = list(csv.reader(hw.split("[nvidia-smi]")[1].split("[topology]")[0].strip().splitlines()))
    hdr = [c.strip() for c in rr[0]]
    hwrows = [dict(zip(hdr, (c.strip() for c in r))) for r in rr[1:]]

# Aggregate telemetry KPIs
busy_pwr, busy_thr, busy_clk, peak_temp, pwr_lim = [], [], [], [], []
for i in sorted(gpu):
    a_ = gpu[i]; b = [x for x in a_ if x[6] >= 50]
    peak_temp.append(max(x[1] for x in a_))
    pwr_lim.append(a_[0][3])
    if b:
        busy_pwr.append(mean([x[2] for x in b]))
        busy_thr.append(sum(1 for x in b if x[5] & 0x4) / len(b) * 100.0)
        busy_clk.append(mean([x[4] for x in b]))

# Overall quality health
gold = Q.get("goldens") or []
gold_ok = sum(x["ok"] for x in gold)
agentic_q = Q.get("agentic") or Q.get("hermes") or {}
agentic_active = {k: v for k, v in agentic_q.items() if not v.get("skipped")}
agentic_ok = sum(1 for v in agentic_active.values() if v.get("ok"))
rc_ok = sum(s["recall"][0] for _, s in MS)
rc_tot = sum(s["recall"][1] for _, s in MS)
wrc_ok = sum(s["warm_recall"][0] for _, s in MS if s["warm_recall"])
wrc_tot = sum(s["warm_recall"][1] for _, s in MS if s["warm_recall"])
na_tot = sum(s["noans"] for _, s in MS)
wna_tot = sum(s["warm_noans"] for _, s in MS)
fmt_ok = (Q.get("format") or {}).get("ok", True) if S else False
loop_ok = (Q.get("loops") or {}).get("ok", ((Q.get("loops") or {}).get("max_repeats") or 0) < 4) if S else False
any_err = (
    any((S.get(t) or {}).get("failed") or (S.get(t) or {}).get("exit", 0) != 0 for t, _ in TAGS if S.get(t))
    or any(s["errors"] for _, s in MS)
    or any(r.get("error") for r in (H_.get("short") or []) + (H_.get("long10k") or []))
    or any(r.get("error") for a_ in ARCH.values() for r in (a_.get("runs") or []))
    or bool(pr.get("error"))
    or any(r.get("error") for r in (wc.get("runs") or []))
)
all_quality_pass = (
    bool(S)
    and (not gold or gold_ok == len(gold))
    and (not agentic_active or agentic_ok == len(agentic_active))
    and (rc_ok == rc_tot and na_tot == 0 and wna_tot == 0)
    and (not wrc_tot or wrc_ok == wrc_tot)
    and fmt_ok and loop_ok and mmlu_ok and gsm_ok and not any_err
)

# Pre-compute key metrics for Hero Summary & Shareable Markdown/Text
s1k1 = S.get("1k_c1") or {}
s1k2 = S.get("1k_c2") or {}
s1k4 = S.get("1k_c4") or {}
s16k = S.get("16k_c1") or {}
ps1k1 = (prevS or {}).get("1k_c1") or {}
ps1k4 = (prevS or {}).get("1k_c4") or {}
PM_MAP = {c["label"]: cellstats(c) for c in (prevS or {}).get("matrix") or []} if prevS else {}
p_pr = (prevS or {}).get("prefix_reuse") or {}

m16 = MS_MAP.get("16K") or {}
m128 = MS_MAP.get("128K") or {}
mmax_lab, mmax = MS[-1] if MS else ("—", {})
pm16 = PM_MAP.get("16K") or {}
pm128 = PM_MAP.get("128K") or {}
pmmax = PM_MAP.get(mmax_lab) or {}

reuse_list = [x for x in (pr.get("same_prefix_new_message_ttft_s") or []) if x is not None]
warm_reuse_best = min(reuse_list) if reuse_list else pr.get("continuation_ttft_s")
warm_reuse_worst = max(reuse_list) if reuse_list else pr.get("continuation_ttft_s")
reuse_speedup = (pr["cold_ttft_s"] / warm_reuse_worst) if (pr.get("cold_ttft_s") and warm_reuse_worst) else None

tp_sz = aval("--tensor-parallel-size") or "?"
max_len_i = int(aval("--max-model-len") or S.get("max_model_len") or 0)
kv_str = cfg.get("kv_cache_line", "").replace("GPU KV cache size: ", "") or "—"
gpu_short = f"{len(hwrows)}× {hwrows[0].get('name', '').replace('NVIDIA GeForce ', '')}" if hwrows else f"cards {cfg.get('cards')}"

# Build shareable Markdown & Plain Text summaries
md_lines = [
    f"### {cfg.get('container')} — {model} ({model_rev}) Benchmark Summary",
    f"- **Run:** `{cfg.get('run_id')}` | **Hardware:** {gpu_short} (TP{tp_sz}, cards `{cfg.get('cards')}`) | **Context:** {max_len_i:,} tok (KV pool: {kv_str})",
    f"- **Data Quality:** {'CLEAN' if not contended else 'CONTENDED'} | **Quality Gates:** {'ALL PASS' if all_quality_pass else 'ATTENTION NEEDED'}",
    "",
    "| Category | Key Metric | Result |" + (f" vs `{prev.name}` |" if prev else ""),
    "|---|---|---:|" + ("---:|" if prev else ""),
]
def add_md_row(cat, label, val_str, now=None, base=None, hb=True):
    if prev:
        ch, _ = pct_delta(now, base, hb)
        dstr = f" {ch:+.1f}% |" if ch is not None else " — |"
    else:
        dstr = ""
    md_lines.append(f"| {cat} | {label} | **{val_str}** |{dstr}")

add_md_row("Decode", "SPEED-Bench 1K ×1 (per-stream)", f"{num(s1k1.get('per_stream_decode_tok_s'), 1, 'tok/s')}", s1k1.get("per_stream_decode_tok_s"), ps1k1.get("per_stream_decode_tok_s"), True)
if ARCH:
    arch_s = " / ".join(f"{ARCH[k]['decode_tok_s']:.0f}" for k in ("code", "reasoning", "prose") if k in ARCH and ARCH[k].get("decode_tok_s"))
    add_md_row("Decode", "Archetypes (Code / Reason / Prose)", f"{arch_s} tok/s")
add_md_row("Throughput", "SPEED-Bench 1K ×4 (aggregate)", f"{num(s1k4.get('output_throughput'), 1, 'tok/s')}", s1k4.get("output_throughput"), ps1k4.get("output_throughput"), True)
add_md_row("Prefill", "16K Cold Prefill", f"{num(m16.get('pre_cold'), 0, 'tok/s')} ({num(m16.get('ttft_cold'), 2, 's')})", m16.get("pre_cold"), pm16.get("pre_cold"), True)
if m128:
    add_md_row("Prefill", "128K Cold Prefill", f"{num(m128.get('pre_cold'), 0, 'tok/s')} ({num(m128.get('ttft_cold'), 2, 's')})", m128.get("pre_cold"), pm128.get("pre_cold"), True)
if mmax_lab not in ("—", "16K", "128K"):
    add_md_row("Max Context", f"{mmax_lab} Cold Prefill / Decode", f"{num(mmax.get('pre_cold'), 0, 'tok/s')} ({num(mmax.get('ttft_cold'), 1, 's')}) / {num(mmax.get('decode'), 1, 'tok/s')}", mmax.get("pre_cold"), pmmax.get("pre_cold"), True)
add_md_row("Prefix Cache", "Agent Reuse TTFT (cold → warm)", f"{num(pr.get('cold_ttft_s'), 2, 's')} → {num(warm_reuse_worst, 3, 's')}")
q_parts = []
if mmlu_sum is not None:
    m_tag = f"MMLU {(mmlu_sum.get('accuracy') or 0)*100:.2f}% ({mmlu_sum.get('correct', 0)}/{mmlu_n}"
    if mmlu_errs:
        m_tag += f", {mmlu_errs} err"
    q_parts.append(m_tag + ")")
elif mmlu_present:
    q_parts.append("MMLU ERROR")
if gsm is not None:
    q_parts.append(f"GSM8K {gsm:.1f}%")
elif gsm_present:
    q_parts.append("GSM8K ERROR")
q_parts.append(f"Goldens {gold_ok}/{len(gold)}")
if agentic_active:
    q_parts.append(f"Agentic {agentic_ok}/{len(agentic_active)}")
q_parts.append(f"Recall {rc_ok}/{rc_tot}" + (f" (warm {wrc_ok}/{wrc_tot})" if wrc_tot else ""))
add_md_row("Quality", "Accuracy & Integrity", " · ".join(q_parts))
if busy_pwr:
    add_md_row("Thermals", "GPU Power / Throttle / Peak Temp", f"{mean(busy_pwr):.0f}/{pwr_lim[0]:.0f} W · {mean(busy_thr):.0f}% thr · {max(peak_temp):.0f} °C")

SHARE_MD = "\n".join(md_lines)
SHARE_TXT = re.sub(r"\*\*|`", "", SHARE_MD).replace("### ", "").replace("|", " ")

# ---------- HTML & CSS ----------
P = []
title = f"{cfg.get('container')} Benchmark — {stamp}"
P.append(f"""<!doctype html><html lang="en" data-theme="dark"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)}</title><style>
:root,[data-theme="dark"]{{
  --bg:#070b14;--bg2:#0c1322;--panel:#111a2e;--panel2:#16223b;--border:#1e2d4a;--border2:#2a3f66;
  --ink:#f1f5f9;--ink2:#cbd5e1;--mut:#8fa3bf;--acc:#38bdf8;--acc2:#a78bfa;--em:#34d399;--amb:#fbbf24;--rose:#fb7185;
  --ok-bg:#064e3b44;--ok-bd:#10b98166;--ok-fg:#6ee7b7;
  --warn-bg:#7f1d1d44;--warn-bd:#ef444466;--warn-fg:#fca5a5;
  --diff-bg:#78350f44;--diff-bd:#f59e0b66;--diff-fg:#fcd34d;
  --grid:#1c2a45;--shadow:0 10px 30px -12px rgba(0,0,0,.55);
}}
[data-theme="light"]{{
  --bg:#f8fafc;--bg2:#f1f5f9;--panel:#ffffff;--panel2:#f8fafc;--border:#e2e8f0;--border2:#cbd5e1;
  --ink:#0f172a;--ink2:#334155;--mut:#64748b;--acc:#0284c7;--acc2:#7c3aed;--em:#059669;--amb:#d97706;--rose:#e11d48;
  --ok-bg:#ecfdf5;--ok-bd:#6ee7b7;--ok-fg:#047857;
  --warn-bg:#fef2f2;--warn-bd:#fca5a5;--warn-fg:#b91c1c;
  --diff-bg:#fffbeb;--diff-bd:#fcd34d;--diff-fg:#b45309;
  --grid:#e2e8f0;--shadow:0 6px 20px -10px rgba(15,23,42,.12);
}}
*{{box-sizing:border-box}}
html{{scroll-behavior:smooth}}
body{{background:var(--bg);color:var(--ink);font:14.5px/1.55 Inter,-apple-system,'Segoe UI',Roboto,sans-serif;margin:0;padding:0}}
.wrap{{max-width:1180px;margin:0 auto;padding:20px 20px 56px}}

/* Top-Line Executive Shareable Card */
.hero{{background:var(--panel);border:1px solid var(--border2);border-radius:18px;box-shadow:var(--shadow);overflow:hidden;margin-bottom:18px;position:relative}}
.hero::before{{content:"";display:block;height:4px;background:linear-gradient(90deg,var(--acc),var(--acc2),var(--em))}}
.hero-inner{{padding:22px 24px 20px}}
.hero-top{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:14px;margin-bottom:14px}}
.hero-title h1{{font-size:24px;font-weight:750;letter-spacing:-.02em;margin:0 0 4px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}}
.hero-meta{{color:var(--mut);font-size:13px;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}
.share-bar{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
.btn{{background:var(--panel2);border:1px solid var(--border2);color:var(--ink);border-radius:9px;padding:6px 12px;font-size:12.5px;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:6px;transition:all .15s}}
.btn:hover{{border-color:var(--acc);color:var(--acc);transform:translateY(-1px)}}
.btn.primary{{background:linear-gradient(135deg,#0284c7,#6366f1);border-color:transparent;color:#fff}}
.btn.primary:hover{{opacity:.92;color:#fff}}

.pills{{display:flex;flex-wrap:wrap;gap:7px;margin-bottom:16px}}
.pill{{display:inline-flex;align-items:center;gap:5px;padding:3px 11px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--border2);background:var(--panel2);color:var(--ink2)}}
.pill.acc{{background:#0ea5e918;border-color:#38bdf855;color:var(--acc)}}
.pill.ok{{background:var(--ok-bg);border-color:var(--ok-bd);color:var(--ok-fg)}}
.pill.warn{{background:var(--warn-bg);border-color:var(--warn-bd);color:var(--warn-fg)}}
.pill.diff{{background:var(--diff-bg);border-color:var(--diff-bd);color:var(--diff-fg)}}

.kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(172px,100%),1fr));gap:12px}}
.kpi{{background:var(--bg2);border:1px solid var(--border);border-radius:13px;padding:14px 15px;display:flex;flex-direction:column;justify-content:space-between}}
.kpi-k{{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:var(--mut);display:flex;justify-content:space-between;align-items:center;gap:4px}}
.kpi-v{{font-size:25px;font-weight:780;color:var(--ink);font-variant-numeric:tabular-nums;line-height:1.18;margin:6px 0 4px;letter-spacing:-.02em}}
.kpi-v .vu{{font-size:13px;font-weight:600;color:var(--mut);margin-left:2px}}
.kpi-sub{{font-size:12px;color:var(--mut);line-height:1.35}}
.dchip{{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap}}
.dchip.up{{background:var(--ok-bg);color:var(--ok-fg);border:1px solid var(--ok-bd)}}
.dchip.down{{background:var(--warn-bg);color:var(--warn-fg);border:1px solid var(--warn-bd)}}
.dchip.flat{{background:var(--panel2);color:var(--mut);border:1px solid var(--border)}}

/* Sticky Section Nav */
.nav{{position:sticky;top:0;z-index:50;background:color-mix(in srgb,var(--bg) 88%,transparent);backdrop-filter:blur(10px);border-bottom:1px solid var(--border);padding:10px 0;margin:0 0 20px;display:flex;flex-wrap:wrap;gap:6px}}
.nav a{{color:var(--mut);text-decoration:none;font-size:12.5px;font-weight:600;padding:5px 11px;border-radius:8px;border:1px solid transparent;transition:all .15s}}
.nav a:hover{{color:var(--acc);background:var(--panel);border-color:var(--border)}}

/* Section Layout */
section{{margin:28px 0}}
h2{{font-size:13.5px;font-weight:750;color:var(--acc);text-transform:uppercase;letter-spacing:.08em;margin:0 0 10px;display:flex;align-items:center;gap:8px}}
h2::after{{content:"";flex:1;height:1px;background:var(--border)}}
.sub{{color:var(--mut);font-size:13px;margin:4px 0 10px}}
.banners{{display:flex;flex-direction:column;gap:8px;margin-bottom:16px}}
.banner{{padding:10px 14px;border-radius:11px;font-size:13.5px;border:1px solid var(--border);background:var(--panel)}}
.banner.ok{{background:var(--ok-bg);border-color:var(--ok-bd);color:var(--ok-fg)}}
.banner.warn{{background:var(--warn-bg);border-color:var(--warn-bd);color:var(--warn-fg)}}
.banner.diff{{background:var(--diff-bg);border-color:var(--diff-bd);color:var(--diff-fg)}}

/* Charts & Tables */
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:14px;margin:10px 0}}
.chart-card{{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:14px 14px 8px}}
.chart-head{{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:4px}}
.chart-head h3{{margin:0;font-size:13px;font-weight:650;color:var(--ink2)}}
.chart-sub{{font-size:11.5px;color:var(--mut)}}
svg{{width:100%;height:auto;display:block}}
.gridline{{stroke:var(--grid);stroke-width:1}}
.ax{{fill:var(--mut);font-size:10px;font-variant-numeric:tabular-nums}}
.axb{{fill:var(--ink2);font-size:11px;font-weight:600}}
.val{{fill:var(--ink);font-size:10px;font-weight:650;font-variant-numeric:tabular-nums}}
.leg{{fill:var(--mut);font-size:10.5px;font-weight:500}}

.tw{{overflow-x:auto;border-radius:14px;border:1px solid var(--border);background:var(--panel);margin:10px 0}}
table{{width:100%;border-collapse:collapse;font-size:13.5px}}
th,td{{padding:9px 13px;text-align:left;border-bottom:1px solid var(--border);vertical-align:middle}}
tr:last-child td,tr:last-child th{{border-bottom:none}}
.matrix td,.matrix thead th{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
.matrix thead th:first-child{{text-align:left}}
.matrix tbody th{{color:var(--ink2);font-weight:600;white-space:nowrap}}
.matrix tr.band th{{background:var(--bg2);color:var(--mut);text-transform:uppercase;letter-spacing:.07em;font-size:11px;font-weight:700;padding:6px 13px}}
.ctxsub{{color:var(--mut);font-size:11px;font-weight:400}}
.kv th{{color:var(--mut);font-weight:600;width:28%;min-width:140px}}
.okc{{color:var(--em);font-weight:650}}.bad{{color:var(--rose);font-weight:650}}.mut{{color:var(--mut)}}
.up{{color:var(--em);font-weight:700}}.down{{color:var(--rose);font-weight:700}}

.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:12px;margin:10px 0}}
.panel-box{{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:14px 16px}}
.panel-box h3{{margin:0 0 8px;font-size:13px;font-weight:700;color:var(--ink2);text-transform:uppercase;letter-spacing:.05em}}
ul.cfg{{margin:0;padding-left:18px;font-size:13px}}ul.cfg li{{margin:5px 0;color:var(--ink2)}}ul.cfg b{{color:var(--mut);font-weight:600}}

.qgrid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr));gap:10px;margin:10px 0}}
.qcard{{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px 14px}}
.qcard.ok{{border-left:3px solid var(--em)}}.qcard.warn{{border-left:3px solid var(--rose)}}.qcard.diff{{border-left:3px solid var(--amb)}}
.qcard .qt{{font-size:12px;font-weight:700;color:var(--mut);text-transform:uppercase;letter-spacing:.05em}}
.qcard .qv{{font-size:18px;font-weight:750;margin:4px 0 2px;font-variant-numeric:tabular-nums}}
.qcard .qs{{font-size:12px;color:var(--mut)}}

details{{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:10px 14px;margin:10px 0}}
summary{{color:var(--acc);font-weight:650;cursor:pointer;font-size:13.5px}}
pre{{background:var(--bg2);padding:12px;border-radius:9px;overflow-x:auto;font-size:11.5px;color:var(--ink2);white-space:pre-wrap;margin:10px 0 2px}}
.toast{{position:fixed;bottom:20px;right:20px;background:var(--ink);color:var(--bg);padding:9px 16px;border-radius:10px;font-size:13px;font-weight:600;opacity:0;transform:translateY(8px);transition:all .2s;pointer-events:none;z-index:200}}
.toast.show{{opacity:1;transform:translateY(0)}}
footer{{color:var(--mut);font-size:12px;margin-top:36px;padding-top:16px;border-top:1px solid var(--border);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}}

@media print{{
  :root,[data-theme="dark"]{{--bg:#fff;--bg2:#f8fafc;--panel:#fff;--panel2:#f8fafc;--border:#cbd5e1;--border2:#94a3b8;--ink:#0f172a;--ink2:#1e293b;--mut:#475569;--acc:#0369a1;--grid:#e2e8f0;--shadow:none}}
  .nav,.share-bar,.toast{{display:none !important}}
  .hero{{break-after:page}}
  .wrap{{max-width:none;padding:0}}
}}
</style></head><body><div class="wrap">""")

# ==================== 1. TOP-LINE SHAREABLE EXECUTIVE SUMMARY ====================
P.append('<div class="hero" id="summary"><div class="hero-inner">')
P.append('<div class="hero-top"><div class="hero-title">')
P.append(f'<h1>{e(cfg.get("container") or "Endpoint")} <span style="color:var(--mut);font-weight:500">·</span> <span style="color:var(--acc)">{e(model)}</span></h1>')
P.append(f'<div class="hero-meta">{e(cfg.get("run_id"))} · rev {e(model_rev or "?")} · {e(cfg.get("base_url"))}/v1 · {e(cfg.get("started", "")[:19])}</div>')
P.append('</div><div class="share-bar">')
P.append('<button class="btn primary" onclick="copyShare(\'md\')">📋 Copy Markdown</button>')
P.append('<button class="btn" onclick="copyShare(\'txt\')">📝 Copy Text</button>')
P.append('<button class="btn" onclick="window.print()">🖨️ Print / PDF</button>')
P.append('<button class="btn" id="themeBtn" onclick="toggleTheme()">☀️ Light</button>')
P.append('</div></div>')

# Status & Hardware Pills
P.append('<div class="pills">')
P.append(f'<span class="pill acc">{e(gpu_short)} · TP{e(tp_sz)} (cards {e(cfg.get("cards"))})</span>')
P.append(f'<span class="pill acc">{max_len_i:,} context · KV {e(kv_str)}</span>')
spec_pill = f"{spec_cfg.get('method', 'spec').upper()} k={spec_cfg.get('num_speculative_tokens', '?')}" if spec_cfg else "No Spec Decode"
if spec_cfg.get("num_speculative_tokens_per_batch_size"):
    spec_pill += " (dynamic)"
P.append(f'<span class="pill">{e(spec_pill)}</span>')
P.append(f'<span class="pill {"ok" if not contended else "warn"}">{"● CLEAN RUN" if not contended else "▲ CONTENDED"}</span>')
P.append(f'<span class="pill {"ok" if all_quality_pass else "warn"}">{"✓ ALL QUALITY GATES PASS" if all_quality_pass else "⚠ CHECK QUALITY GATES"}</span>')
if prev:
    P.append(f'<span class="pill diff">Δ vs {e(prev.name)} ({"same cfg" if same_cfg else "cfg changed"})</span>')
P.append('</div>')

# 6 Hero KPI Tiles
P.append('<div class="kpi-grid">')

# KPI 1: Single-Stream Decode
_, d_dec = pct_delta(s1k1.get("per_stream_decode_tok_s"), ps1k1.get("per_stream_decode_tok_s"), True)
sub1 = f"TTFT {num(s1k1.get('median_ttft_ms'), 0, 'ms')} · acc {num((s1k1.get('spec') or {}).get('mean_acceptance_length'), 2)}"
if s1k1.get("ms_per_step"):
    sub1 += f" · {s1k1['ms_per_step']:.2f} ms/step"
P.append(f'<div class="kpi"><div class="kpi-k"><span>1K ×1 Decode</span>{d_dec}</div>'
         f'<div class="kpi-v">{num(s1k1.get("per_stream_decode_tok_s"), 1)}<span class="vu">tok/s</span></div>'
         f'<div class="kpi-sub">{e(sub1)}</div></div>')

# KPI 2: Multi-Stream Throughput (x4)
_, d_c4 = pct_delta(s1k4.get("output_throughput"), ps1k4.get("output_throughput"), True)
sub2 = f"×2: {num(s1k2.get('output_throughput'), 1)} tok/s · ×4/stream: {num(s1k4.get('per_stream_decode_tok_s'), 1)}"
P.append(f'<div class="kpi"><div class="kpi-k"><span>1K ×4 Aggregate</span>{d_c4}</div>'
         f'<div class="kpi-v">{num(s1k4.get("output_throughput"), 1)}<span class="vu">tok/s</span></div>'
         f'<div class="kpi-sub">{e(sub2)}</div></div>')

# KPI 3: Cold Prefill (16K & Max Context)
_, d_pre = pct_delta(m16.get("pre_cold"), pm16.get("pre_cold"), True)
sub3 = f"16K TTFT {num(m16.get('ttft_cold'), 2, 's')}"
if m128:
    sub3 += f" · 128K {num(m128.get('pre_cold'), 0)} tok/s"
if mmax_lab not in ("—", "16K", "128K"):
    sub3 += f" · {mmax_lab} {num(mmax.get('ttft_cold'), 0, 's')}"
P.append(f'<div class="kpi"><div class="kpi-k"><span>16K Cold Prefill</span>{d_pre}</div>'
         f'<div class="kpi-v">{num(m16.get("pre_cold"), 0)}<span class="vu">tok/s</span></div>'
         f'<div class="kpi-sub">{e(sub3)}</div></div>')

# KPI 4: Agent Prefix Reuse
p_cold_pr = p_pr.get("cold_ttft_s")
p_reuse_l = [x for x in (p_pr.get("same_prefix_new_message_ttft_s") or []) if x is not None]
p_warm_worst = max(p_reuse_l) if p_reuse_l else None
_, d_pr = pct_delta(warm_reuse_worst, p_warm_worst, False)
sub4 = f"Cold {num(pr.get('cold_ttft_s'), 2, 's')} ({num(pr.get('prompt_tokens'), 0)} tok)"
if reuse_speedup:
    sub4 += f" · {reuse_speedup:.1f}× speedup"
P.append(f'<div class="kpi"><div class="kpi-k"><span>Agent Prefix Reuse</span>{d_pr}</div>'
         f'<div class="kpi-v">{num(warm_reuse_worst, 3)}<span class="vu">s</span></div>'
         f'<div class="kpi-sub">{e(sub4)}</div></div>')

# KPI 5: Accuracy & Quality Gate
q_hero = f"{(mmlu_sum.get('accuracy') or 0)*100:.1f}%" if mmlu_sum is not None else (f"{gsm:.1f}%" if gsm is not None else f"{gold_ok}/{len(gold)}")
q_label = "MMLU-1140" if mmlu_sum is not None else ("GSM8K Chat" if gsm is not None else "Goldens")
q_subs = []
if mmlu_sum is not None and mmlu_errs:
    q_subs.append(f"MMLU {mmlu_errs} err")
if mmlu_sum is not None and gsm is not None:
    q_subs.append(f"GSM8K {gsm:.1f}%")
q_subs.append(f"Goldens {gold_ok}/{len(gold)}")
if agentic_active:
    q_subs.append(f"Agentic {agentic_ok}/{len(agentic_active)}")
q_subs.append(f"Recall {rc_ok}/{rc_tot}")
_, d_q = pct_delta((mmlu_sum.get("accuracy") or 0) * 100 if mmlu_sum is not None else gsm,
                   (prev_mmlu or {}).get("summary", {}).get("accuracy", 0) * 100 if (mmlu_sum is not None and prev_mmlu) else prev_gsm, True)
P.append(f'<div class="kpi"><div class="kpi-k"><span>{e(q_label)}</span>{d_q}</div>'
         f'<div class="kpi-v">{e(q_hero)}</div>'
         f'<div class="kpi-sub">{e(" · ".join(q_subs))}</div></div>')

# KPI 6: GPU Power & Thermals
pwr_v = f"{mean(busy_pwr):.0f}" if busy_pwr else "—"
pwr_u = f"/ {pwr_lim[0]:.0f} W" if pwr_lim else ""
sub6 = f"{mean(busy_thr):.0f}% pwr-throttled · {mean(busy_clk):.0f} MHz · peak {max(peak_temp):.0f} °C" if busy_pwr else "No GPU telemetry"
P.append(f'<div class="kpi"><div class="kpi-k"><span>GPU Power (Busy)</span></div>'
         f'<div class="kpi-v">{pwr_v}<span class="vu">{e(pwr_u)}</span></div>'
         f'<div class="kpi-sub">{e(sub6)}</div></div>')

P.append('</div></div></div>')  # end hero

# Sticky nav
P.append('<nav class="nav">'
         '<a href="#summary">Summary</a>'
         '<a href="#decode">Decode &amp; Concurrency</a>'
         '<a href="#matrix">Context Matrix</a>'
         '<a href="#agents">Prefix &amp; Agents</a>'
         '<a href="#quality">Quality &amp; Accuracy</a>'
         + ('<a href="#compare">Baseline Diff</a>' if prev else '')
         + '<a href="#telemetry">GPU Telemetry</a>'
         '<a href="#config">Config &amp; Host</a>'
         '</nav>')

# Alerts / Warnings
banners = []
if cfg.get("smoke") == "1":
    banners.append('<div class="banner warn"><b>Smoke run:</b> tiny sizes for harness verification only. Do not compare with full runs.</div>')
cw = cfg.get("concurrent_with", "none")
if cw and cw != "none":
    banners.append(f'<div class="banner diff"><b>Concurrent run:</b> ran simultaneously with <code>{e(cw)}</code> (shared host CPU/RAM/PCIe).</div>')
if contended:
    banners.append('<div class="banner warn"><b>Traffic contention detected:</b> '
                   + ", ".join(f"{e(k)} ({v['seconds_above_own']}/{v['seconds']}s)" for k, v in contended.items()) + '</div>')
if na_tot or wna_tot:
    banners.append(f'<div class="banner warn"><b>No-answer matrix runs:</b> {na_tot + wna_tot} run(s) exhausted max_tokens during reasoning.</div>')
if not mmlu_ok:
    banners.append(f'<div class="banner warn"><b>MMLU gate failed:</b> {mmlu_errs} API error(s), n={mmlu_n}' + (f', {mmlu_nolet} no-letter' if mmlu_nolet else '') + '.</div>')
if not gsm_ok:
    gsm_msg = f'invalid responses {gsm_invalid:.1f}% (>5.0%)' if gsm is not None else 'no Accuracy line parsed from gsm8k-chat.log'
    banners.append(f'<div class="banner warn"><b>GSM8K gate failed:</b> {e(gsm_msg)}.</div>')
if banners:
    P.append('<div class="banners">' + "".join(banners) + '</div>')

# ==================== 2. DECODE & CONCURRENCY ====================
P.append('<section id="decode"><h2>Decode &amp; Concurrency</h2>')

if ARCH:
    P.append('<div class="sub">Workload archetype decode (temp 0) separates raw engine step latency (<code>ms/step</code>) from speculative decoding acceptance differences across content types.</div>')
    P.append('<div class="tw"><table class="matrix"><thead><tr><th>Workload Archetype</th><th>Decode (tok/s)</th><th>Engine Step (ms/step)</th><th>Accept Length</th><th>Accept Rate</th><th>Median TTFT (s)</th></tr></thead><tbody>')
    for aid in ("code", "reasoning", "prose"):
        if aid in ARCH:
            a_ = ARCH[aid]; sp = a_.get("spec") or {}
            P.append(f"<tr><th>{e(a_.get('label', aid))}</th><td><b>{num(a_.get('decode_tok_s'), 1)}</b></td>"
                     f"<td>{num(a_.get('ms_per_step'), 2)}</td><td>{num(sp.get('mean_acceptance_length'), 2)}</td>"
                     f"<td>{num((sp.get('per_token_accept_rate') or 0) * 100 if sp.get('per_token_accept_rate') is not None else None, 1, '%')}</td>"
                     f"<td>{num(a_.get('ttft_s'), 3)}</td></tr>")
    P.append('</tbody></table></div>')

P.append('<div class="sub">SPEED-Bench (<code>vllm bench serve</code>, 1,024 output tokens, salted prompts, server-default sampling) + short chat headline.</div>')
ms_ = lambda b, k, d=0, div=1: num(b[k] / div, d) if b.get(k) is not None else "—"
srows = [
    ("Throughput & Decode", None),
    ("Requests ok / failed", lambda r, b: f"{b.get('completed', '—')} / {b.get('failed', '—')}"),
    ("Aggregate output (tok/s)", lambda r, b: ms_(b, "output_throughput", 1)),
    ("Total in+out (tok/s)", lambda r, b: ms_(b, "total_token_throughput", 0)),
    ("Per-stream decode (tok/s)", lambda r, b: num(r.get("per_stream_decode_tok_s"), 1)),
    ("Engine step time (ms/step)", lambda r, b: num(r.get("ms_per_step"), 2)),
    ("Latency (ms)", None),
    ("TTFT median / p90 / p99", lambda r, b: f"{ms_(b, 'median_ttft_ms')} / {ms_(b, 'p90_ttft_ms')} / {ms_(b, 'p99_ttft_ms')}"),
    ("TPOT mean / p99", lambda r, b: f"{ms_(b, 'mean_tpot_ms', 2)} / {ms_(b, 'p99_tpot_ms', 2)}"),
    ("ITL mean / p99", lambda r, b: f"{ms_(b, 'mean_itl_ms', 2)} / {ms_(b, 'p99_itl_ms', 2)}"),
    ("E2E median / p99 (s)", lambda r, b: f"{ms_(b, 'median_e2el_ms', 2, 1000)} / {ms_(b, 'p99_e2el_ms', 2, 1000)}"),
    ("Speculative Decoding", None),
    ("Acceptance length / rate", lambda r, b: f"{num((r.get('spec') or {}).get('mean_acceptance_length') or b.get('spec_decode_acceptance_length'), 2)} · {num(((r.get('spec') or {}).get('per_token_accept_rate') or 0) * 100 if (r.get('spec') or {}).get('per_token_accept_rate') is not None else b.get('spec_decode_acceptance_rate'), 1)}%"),
]
P.append('<div class="tw"><table class="matrix"><thead><tr><th>Metric</th>' + "".join(f"<th>{e(l)}</th>" for _, l in TAGS) + '</tr></thead><tbody>')
for lab, fn in srows:
    if fn is None:
        P.append(f'<tr class="band"><th colspan="{len(TAGS) + 1}">{e(lab)}</th></tr>')
    else:
        P.append(f'<tr><th>{e(lab)}</th>' + "".join(f'<td>{e(fn(S.get(t) or {}, B[t]))}</td>' for t, _ in TAGS) + '</tr>')
P.append('</tbody></table></div>')

P.append('<div class="charts">')
cc = [("1K ×1", "1k_c1"), ("1K ×2", "1k_c2"), ("1K ×4", "1k_c4"), ("16K ×1", "16k_c1")]
P.append(chart_bars("SPEED-Bench Throughput (tok/s)", [l for l, _ in cc],
                    [("Aggregate", [B[t].get("output_throughput") for _, t in cc]),
                     ("Per-stream", [(S.get(t) or {}).get("per_stream_decode_tok_s") for _, t in cc])], "tok/s", "{:,.0f}"))
if ARCH:
    P.append(chart_bars("Workload Archetype Decode (tok/s)",
                        [ARCH[k]["label"] for k in ("code", "reasoning", "prose") if k in ARCH],
                        [("Decode tok/s", [ARCH[k].get("decode_tok_s") for k in ("code", "reasoning", "prose") if k in ARCH])], "tok/s", "{:,.0f}"))
pos = [[p * 100 for p in (B[t].get("spec_decode_per_position_acceptance_rates") or [])] for t, _ in TAGS]
npos = max((len(x) for x in pos), default=0)
if npos:
    P.append(chart_bars("Speculative Draft Acceptance by Position (%)", [f"pos {i}" for i in range(npos)],
                        [(l, [(pos[j][i] if i < len(pos[j]) else None) for i in range(npos)]) for j, (_, l) in enumerate(TAGS)], "%", "{:,.0f}"))
P.append('</div></section>')

# ==================== 3. CONTEXT-SIZE MATRIX ====================
if MS:
    P.append('<section id="matrix"><h2>Context-Size Matrix (Cold vs Warm Prefix Cache)</h2>')
    P.append('<div class="tw"><table class="matrix"><thead><tr><th>Metric</th>'
             + "".join(f"<th>{e(l)}<div class='ctxsub'>≈{num(s['tokens'], 0)} tok · {s['n']}r</div></th>" for l, s in MS)
             + '</tr></thead><tbody>')
    mrows = [
        ("Cold prefill speed", "pre_cold", 0, "tok/s"),
        ("Mean decode speed", "decode", 1, "tok/s"),
        ("Engine step time", "ms_step", 2, "ms"),
        ("Cold TTFT (median)", "ttft_cold", 2, "s"),
        ("Warm TTFT (median)", "ttft_warm", 3, "s"),
        ("Cold E2E (median)", "e2e_cold", 2, "s"),
        ("Warm E2E (median)", "e2e_warm", 2, "s"),
        ("Cold / Warm output tok/s", None, 0, ""),
    ]
    for lab, k, n_, u in mrows:
        if k is None:
            P.append(f"<tr><th>{e(lab)}</th>" + "".join(f"<td>{num(s['thr_cold'], 1)} / {num(s['thr_warm'], 1)}</td>" for _, s in MS) + "</tr>")
        else:
            P.append(f"<tr><th>{e(lab)}</th>" + "".join(f"<td>{num(s[k], n_, u)}</td>" for _, s in MS) + "</tr>")
    P.append("<tr><th>Speculative acceptance</th>" + "".join(
        f"<td>{num(s['acc'], 2)}<div class='ctxsub'>{num(s['acc_rate'] * 100, 1) + '%' if s['acc_rate'] is not None else '—'}</div></td>" for _, s in MS) + "</tr>")
    if any(s["cached_pct"] is not None for _, s in MS):
        P.append("<tr><th>Warm cache hit %</th>" + "".join(f"<td>{num(s['cached_pct'], 1, '%')}</td>" for _, s in MS) + "</tr>")
    P.append("<tr><th>Cold fact recall</th>" + "".join(
        f"<td class='{'okc' if s['recall'][0] == s['recall'][1] and not s['noans'] else 'bad'}'>{s['recall'][0]}/{s['recall'][1]}"
        + (f"<div class='ctxsub'>{s['noans']} no ans</div>" if s['noans'] else "") + "</td>" for _, s in MS) + "</tr>")
    if any(s["warm_recall"] for _, s in MS):
        P.append("<tr><th>Warm fact recall</th>" + "".join(
            (f"<td class='{'okc' if s['warm_recall'][0] == s['warm_recall'][1] else 'bad'}'>{s['warm_recall'][0]}/{s['warm_recall'][1]}</td>"
             if s["warm_recall"] else "<td class='mut'>—</td>") for _, s in MS) + "</tr>")
    P.append('</tbody></table></div>')

    G = [l for l, _ in MS]
    P.append('<div class="charts">')
    P.append(chart_bars("Cold Prefill Speed by Context (tok/s)", G, [("Cold prefill", [s["pre_cold"] for _, s in MS])], "tok/s", "{:,.0f}"))
    P.append(chart_bars("Mean Decode Speed by Context (tok/s)", G, [("Decode", [s["decode"] for _, s in MS])], "tok/s", "{:,.0f}"))
    P.append(chart_bars("Cold vs Warm TTFT (s)", G, [("Cold TTFT", [s["ttft_cold"] for _, s in MS]), ("Warm TTFT", [s["ttft_warm"] for _, s in MS])], "s", "{:,.2f}"))
    P.append('</div></section>')

# ==================== 4. AGENT PREFIX REUSE & WARM CONCURRENCY ====================
if pr or wc:
    P.append('<section id="agents"><h2>Agent Prefix Reuse &amp; Long-Context Concurrency</h2><div class="charts">')
    if pr:
        P.append(chart_bars("Agent-Turn TTFT on Shared Prefix (s)",
                            ["Cold Turn 1", "New Msg 1", "New Msg 2", "Continuation"],
                            [("TTFT (s)", [pr.get("cold_ttft_s")] + list(pr.get("same_prefix_new_message_ttft_s") or [None, None]) + [pr.get("continuation_ttft_s")])],
                            "s", "{:.3f}", f"{num(pr.get('prompt_tokens'), 0)} shared tokens"))
    P.append('<div class="panel-box"><h3>Agentic &amp; Warm Concurrency Summary</h3><table class="kv">')
    if pr:
        P.append(f"<tr><th>Shared prefix size</th><td>{num(pr.get('prompt_tokens'), 0, 'tokens')}</td></tr>")
        P.append(f"<tr><th>Cold turn 1 TTFT</th><td>{num(pr.get('cold_ttft_s'), 3, 's')}</td></tr>")
        P.append(f"<tr><th>New message TTFTs</th><td>{', '.join(num(x, 3, 's') for x in pr.get('same_prefix_new_message_ttft_s') or []) or '—'}</td></tr>")
        P.append(f"<tr><th>Continuation TTFT</th><td>{num(pr.get('continuation_ttft_s'), 3, 's')}</td></tr>")
    if wc:
        P.append(f"<tr><th>Warm 2-stream prefix</th><td>{num(wc.get('prompt_tokens'), 0, 'tokens')} (prime TTFT {num(wc.get('cold_prime_ttft_s'), 2, 's')})</td></tr>")
        P.append(f"<tr><th>Warm 2-stream agg</th><td><b>{num(wc.get('aggregate_tok_s'), 1, 'tok/s')}</b> · per-stream {num(wc.get('per_stream_decode_tok_s'), 1, 'tok/s')}</td></tr>")
        P.append(f"<tr><th>Warm 2-stream TTFT</th><td>{', '.join(num(x, 3, 's') for x in wc.get('ttft_s') or [])}</td></tr>")
    P.append('</table></div></div></section>')

# ==================== 5. QUALITY, AGENTIC & ACCURACY GATES ====================
P.append('<section id="quality"><h2>Quality, Agentic &amp; Accuracy Gates</h2><div class="qgrid">')
if mmlu_sum is not None:
    sub_m = f"{mmlu_sum.get('correct', 0)}/{mmlu_n} · {mmlu_sum.get('seconds', '?')}s"
    if mmlu_errs:
        sub_m += f" · {mmlu_errs} err"
    if mmlu_nolet:
        sub_m += f" · {mmlu_nolet} no-letter"
    if mmlu_agree:
        sub_m += f" · {mmlu_agree[0]}/{mmlu_agree[1]} ({100*mmlu_agree[0]/mmlu_agree[1]:.1f}%) match prev"
    P.append(f'<div class="qcard {"ok" if mmlu_ok else "warn"}"><div class="qt">MMLU Letter-Logit</div><div class="qv">{(mmlu_sum.get("accuracy") or 0)*100:.2f}%</div><div class="qs">{e(sub_m)}</div></div>')
elif mmlu_present:
    P.append('<div class="qcard warn"><div class="qt">MMLU Letter-Logit</div><div class="qv">ERROR</div><div class="qs">Invalid or unreadable mmlu.json</div></div>')
if gsm is not None:
    P.append(f'<div class="qcard {"ok" if gsm_ok else "warn"}"><div class="qt">GSM8K Chat</div><div class="qv">{gsm:.1f}%</div>'
             f'<div class="qs">invalid {num(gsm_invalid, 1, "%")}</div></div>')
elif gsm_present:
    P.append('<div class="qcard warn"><div class="qt">GSM8K Chat</div><div class="qv">ERROR</div><div class="qs">No accuracy line in gsm8k-chat.log</div></div>')
if gold:
    P.append(f'<div class="qcard {"ok" if gold_ok == len(gold) else "warn"}"><div class="qt">Golden Answers</div><div class="qv">{gold_ok}/{len(gold)}</div><div class="qs">Deterministic short checks</div></div>')
if agentic_q:
    a_detail = " · ".join(f"{k.replace('_', ' ')}: {'skip' if v.get('skipped') else ('✓' if v.get('ok') else '✗')}" for k, v in agentic_q.items())
    P.append(f'<div class="qcard {"ok" if agentic_ok == len(agentic_active) else "warn"}"><div class="qt">Agentic Checks</div><div class="qv">{agentic_ok}/{len(agentic_active)}</div><div class="qs">{e(a_detail)}</div></div>')
P.append(f'<div class="qcard {"ok" if (rc_ok == rc_tot and na_tot == 0 and wna_tot == 0 and (not wrc_tot or wrc_ok == wrc_tot)) else "warn"}"><div class="qt">Long-Context Recall</div>'
         f'<div class="qv">{rc_ok}/{rc_tot}' + (f' <span style="font-size:13px;color:var(--mut)">(warm {wrc_ok}/{wrc_tot})</span>' if wrc_tot else '') + '</div>'
         f'<div class="qs">Head/mid/tail archive IDs across all lengths</div></div>')
lp = Q.get("loops") or {}
P.append(f'<div class="qcard {"ok" if (fmt_ok and loop_ok) else "warn"}"><div class="qt">Format &amp; Loops</div>'
         f'<div class="qv">{"PASS" if (fmt_ok and loop_ok) else "FAIL"}</div>'
         f'<div class="qs">JSON {"pass" if fmt_ok else "FAIL"} · max {lp.get("max_repeats", "—")}× ({lp.get("words", "—")}w)</div></div>')
if needle:
    n_ok = sum(v[0] for v in needle.values()); n_tot = sum(v[1] for v in needle.values())
    P.append(f'<div class="qcard {"ok" if n_ok == n_tot else "warn"}"><div class="qt">Needle Grid</div><div class="qv">{n_ok:g}/{n_tot}</div>'
             f'<div class="qs">' + " · ".join(f"{k//1024}K {v[0]:g}/{v[1]}" for k, v in sorted(needle.items())) + '</div></div>')
P.append('</div>')

if gold:
    pgold = {x["id"]: x for x in ((prevS or {}).get("quality") or {}).get("goldens") or []}
    P.append('<details><summary>Detailed Golden Checks &amp; Agentic Evidence (' + f'{gold_ok}/{len(gold)} goldens'
             + (f', {agentic_ok}/{len(agentic_active)} agentic' if agentic_active else '') + ')</summary>')
    P.append('<div class="tw"><table><thead><tr><th>Check</th><th>Status</th><th>Expected</th><th>Got</th><th>Previous</th></tr></thead><tbody>')
    for x in gold:
        pv = pgold.get(x["id"], {}).get("got")
        P.append(f"<tr><th>{e(x['id'])}</th><td class='{'okc' if x['ok'] else 'bad'}'>{'✓ pass' if x['ok'] else '✗ fail'}</td>"
                 f"<td>{e(x['expected'])}</td><td>{e((x.get('got') or x.get('error') or '')[:80])}</td><td class='mut'>{e((pv or '—')[:80])}</td></tr>")
    for ak, av in agentic_q.items():
        st_cls = "mut" if av.get("skipped") else ("okc" if av.get("ok") else "bad")
        st_txt = "skip" if av.get("skipped") else ("✓ pass" if av.get("ok") else "✗ fail")
        P.append(f"<tr><th>agentic:{e(ak)}</th><td class='{st_cls}'>{st_txt}</td>"
                 f"<td>valid</td><td colspan='2' class='mut'>{e(str(av.get('detail') or av.get('error') or '')[:140])}</td></tr>")
    P.append('</tbody></table></div></details>')
P.append('</section>')

# ==================== 6. BASELINE COMPARISON ====================
if prev and cfg.get("smoke") != "1":
    PH = prevS.get("headline") or {}
    PARCH = prevS.get("archetypes") or {}
    P.append(f'<section id="compare"><h2>Comparison vs {e(prev.name)}</h2>')
    P.append(f'<div class="sub">Serving config: <b>{"identical" if same_cfg else "changed"}</b> · Green = faster/better, Red = slower/worse.</div>')
    crows = []
    def add_cmp(lab, now, then, hb, d=1, unit=""):
        if now is None and then is None:
            return
        _, chip = pct_delta(now, then, hb)
        crows.append(f"<tr><th>{e(lab)}</th><td>{num(now, d, unit)}</td><td class='mut'>{num(then, d, unit)}</td><td>{chip or '<span class=\"mut\">—</span>'}</td></tr>")
    for t, l in TAGS:
        add_cmp(f"SPEED-Bench {l} aggregate", (S.get(t) or {}).get("output_throughput"), (prevS.get(t) or {}).get("output_throughput"), True, 1, "tok/s")
        add_cmp(f"SPEED-Bench {l} per-stream", (S.get(t) or {}).get("per_stream_decode_tok_s"), (prevS.get(t) or {}).get("per_stream_decode_tok_s"), True, 1, "tok/s")
        if t == "16k_c1":
            add_cmp(f"SPEED-Bench {l} median TTFT", (S.get(t) or {}).get("median_ttft_ms"), (prevS.get(t) or {}).get("median_ttft_ms"), False, 0, "ms")
    for aid in ("code", "reasoning", "prose"):
        if aid in ARCH and aid in PARCH:
            add_cmp(f"Archetype {ARCH[aid]['label']} decode", ARCH[aid].get("decode_tok_s"), PARCH[aid].get("decode_tok_s"), True, 1, "tok/s")
            add_cmp(f"Archetype {ARCH[aid]['label']} step time", ARCH[aid].get("ms_per_step"), PARCH[aid].get("ms_per_step"), False, 2, "ms")
    for l, s in MS:
        if l in PM_MAP:
            add_cmp(f"Matrix {l} cold prefill", s["pre_cold"], PM_MAP[l]["pre_cold"], True, 0, "tok/s")
            add_cmp(f"Matrix {l} cold TTFT", s["ttft_cold"], PM_MAP[l]["ttft_cold"], False, 2, "s")
            add_cmp(f"Matrix {l} decode", s["decode"], PM_MAP[l]["decode"], True, 1, "tok/s")
    if mmlu_sum is not None and prev_mmlu and mmlu_sum.get("accuracy") is not None and (prev_mmlu.get("summary") or {}).get("accuracy") is not None:
        add_cmp("MMLU-1140 accuracy", mmlu_sum["accuracy"] * 100, prev_mmlu["summary"]["accuracy"] * 100, True, 2, "%")
    if gsm is not None and prev_gsm is not None:
        add_cmp("GSM8K accuracy", gsm, prev_gsm, True, 1, "%")
    P.append('<div class="tw"><table class="matrix"><thead><tr><th>Metric</th><th>This Run</th><th>Baseline</th><th>Delta</th></tr></thead><tbody>'
             + "".join(crows) + '</tbody></table></div></section>')

# ==================== 7. GPU & HOST TELEMETRY ====================
P.append('<section id="telemetry"><h2>GPU &amp; Host Telemetry</h2>')
if gpu:
    t0 = min(x[0] for v in gpu.values() for x in v)
    t_span = max(x[0] for v in gpu.values() for x in v) - t0
    caps = sorted({v[0][3] for v in gpu.values()})
    P.append(f'<div class="sub">1 Hz sampling over {t_span:,.0f} s · cards {e(cfg.get("cards"))}. Dashed line = configured power limit.</div><div class="charts">')
    P.append(chart_lines("GPU Power Draw (W)", [(f"GPU {i}", [(x[0] - t0, x[2]) for x in gpu[i]]) for i in sorted(gpu)], "W", 0, max(caps) * 1.08, caps))
    P.append(chart_lines("GPU SM Clock (MHz)", [(f"GPU {i}", [(x[0] - t0, x[4]) for x in gpu[i]]) for i in sorted(gpu)], "MHz", 0))
    P.append(chart_lines("GPU Core Temperature (°C)", [(f"GPU {i}", [(x[0] - t0, x[1]) for x in gpu[i]]) for i in sorted(gpu)], "°C", 20))
    if hs:
        P.append(chart_lines("Host CPU Busy (%) &amp; Tctl (°C)", [("CPU %", [(h[0] - t0, h[1]) for h in hs]), ("Tctl °C", [(h[0] - t0, h[3]) for h in hs])], "", 0, 100))
    P.append('</div><div class="tw"><table class="kv">')
    for i in sorted(gpu):
        a_ = gpu[i]; b = [x for x in a_ if x[6] >= 50]
        nm = next((d.get("name", "").replace("NVIDIA GeForce ", "") for d in hwrows if d.get("index") == str(i)), "")
        P.append(f"<tr><th>GPU {i} · {e(nm)}</th><td>temp avg {mean([x[1] for x in a_]):.1f} °C (max {max(x[1] for x in a_):.0f} °C) · "
                 f"power avg {mean([x[2] for x in a_]):.1f} W / limit {a_[0][3]:.0f} W"
                 + (f" · busy ({len(b)}s): pwr-throttled {sum(1 for x in b if x[5] & 0x4)/len(b):.0%}, SM {mean([x[4] for x in b]):.0f} MHz" if b else "") + "</td></tr>")
    if hs:
        tcs = [h[3] for h in hs if h[3] is not None]
        P.append(f"<tr><th>Host CPU</th><td>avg {mean([h[1] for h in hs]):.0f}% (max {max(h[1] for h in hs):.0f}%) · max load {max(h[2] for h in hs):.1f} / {e(host.get('threads', '?'))}t"
                 + (f" · Tctl max {max(tcs):.0f} °C" if tcs else "") + "</td></tr>")
    P.append('</table></div>')
P.append('</section>')

# ==================== 8. SERVING CONFIGURATION & HOST ====================
P.append('<section id="config"><h2>Serving Configuration &amp; Host</h2><div class="grid2">')
P.append('<div class="panel-box"><h3>Serving Stack</h3><ul class="cfg">')
P.append(f'<li><b>Endpoint:</b> {e(cfg.get("container"))} @ {e(cfg.get("base_url"))}/v1 ({e(S.get("model", "?"))})</li>')
P.append(f'<li><b>Model:</b> {e(model)} @ <code>{e(model_rev)}</code></li>')
P.append(f'<li><b>Image:</b> <code>{e(cfg.get("image", "").split(":")[-1])}</code></li>')
P.append(f'<li><b>Overlay:</b> <code>{e(cfg.get("vllm_overlay"))}</code></li>')
P.append(f'<li><b>Topology:</b> TP{e(tp_sz)} on cards {e(cfg.get("cards"))}</li>')
P.append(f'<li><b>Context / KV:</b> {max_len_i:,} tok · KV pool {e(kv_str)} · GMU {e(aval("--gpu-memory-utilization") or "?")}</li>')
P.append(f'<li><b>Batching:</b> max_num_seqs={e(aval("--max-num-seqs") or "?")} · max_num_batched_tokens={e(aval("--max-num-batched-tokens") or "?")}</li>')
if serve_env:
    P.append(f'<li><b>Tuning Env:</b> <code>{e(" ".join(serve_env))}</code></li>')
P.append('</ul></div>')

P.append('<div class="panel-box"><h3>Host Hardware</h3><ul class="cfg">')
P.append(f'<li><b>CPU:</b> {e(host.get("cpu", "—"))} ({e(host.get("threads", "?"))} threads)</li>')
P.append(f'<li><b>Memory:</b> {e(host.get("mem_total_gib", "?"))} GiB RAM</li>')
P.append(f'<li><b>Board:</b> {e(host.get("board", "—"))}</li>')
P.append(f'<li><b>OS / Kernel:</b> {e(host.get("os", "—"))} · {e(host.get("kernel", "?"))}</li>')
P.append(f'<li><b>GPUs:</b> {e(gpu_short)} · NVIDIA driver {e(host.get("driver", "?"))}</li>')
P.append('</ul></div></div>')

P.append('<details><summary>Full Serving Flags &amp; Raw Run Config</summary><pre>' + e((D / "run-config.txt").read_text() if (D / "run-config.txt").exists() else "") + '</pre></details>')
P.append('</section>')

P.append(f'<footer><span>vllm-honest-bench · self-contained HTML (no CDN) · {e(D.name)}</span><span>Full JSON embedded in #run-data</span></footer>')
P.append('</div><div class="toast" id="toast">Copied to clipboard!</div>')
P.append('<script type="application/json" id="run-data">' + e(json.dumps({"config": cfg, "summary": S})) + '</script>')
P.append('<script>const SHARE=' + json.dumps({"md": SHARE_MD, "txt": SHARE_TXT}) + """;
function toast(m){const t=document.getElementById('toast');t.textContent=m;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2000);}
function copyShare(k){navigator.clipboard.writeText(SHARE[k]).then(()=>toast(k==='md'?'Copied Markdown summary!':'Copied plain-text summary!')).catch(()=>{const ta=document.createElement('textarea');ta.value=SHARE[k];document.body.appendChild(ta);ta.select();document.execCommand('copy');ta.remove();toast('Copied summary!');});}
function toggleTheme(){const r=document.documentElement;const cur=r.getAttribute('data-theme');const nxt=cur==='dark'?'light':'dark';r.setAttribute('data-theme',nxt);document.getElementById('themeBtn').textContent=nxt==='dark'?'☀️ Light':'🌙 Dark';}
</script></body></html>""")
print("\n".join(P))
if cli.check and not all_quality_pass:
    raise SystemExit(1)
