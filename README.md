# vllm-honest-bench-speed-and-quality-tests

**An honest, end-to-end speed, long-context, prefix-cache, and quality-gate benchmark harness for any live OpenAI-compatible vLLM endpoint (any GPU, any model, Docker or native Python).**

Most local LLM benchmarks quote a single cherry-picked `tok/s` number on a short, repetitive prompt without checking whether quantization, aggressive speculative settings, or aggressive undervolting quietly broke accuracy, tool calling, or long-context recall.

`vllm-honest-bench` runs both **speed** and **quality** against your live server in one reproducible command and produces a clean text summary plus a **single-file dark/light HTML report** with inline SVG charts, live GPU/CPU telemetry timelines, Copy-Markdown/Text buttons, and automatic `--baseline` delta chips.

---

## What It Measures

1. **Workload-Archetype Decode (Separating Real Engine Speed from Draft Acceptance):**
   - Runs **Code generation**, **Technical analysis**, and **Narrative prose** at `temperature=0`, reporting both **`tok/s`** and raw **`ms/step`** (`1000 * accept_len / tok_s`, or `1000 / tok_s` without speculative decoding).
   - Makes it impossible to confuse high speculative acceptance on boilerplate code with raw engine speed.
2. **SPEED-Bench Concurrency Sweep (`vllm bench serve`):**
   - Salted prompts at `1K x1`, `1K x2`, `1K x4`, and `16K x1` (`1,024` output tokens): aggregate throughput, per-stream decode, median/p90/p99 TTFT, TPOT, ITL, E2E, and per-position speculative acceptance rates.
3. **Cold vs. Warm Prefix-Cache Context-Size Matrix:**
   - Automatically scales from `16K` up to your server's configured `max_model_len` (e.g., `16K, 32K, 64K, 128K, 256K, 512K, 1M`).
   - Measures cold prefill `tok/s`, cold vs. warm TTFT, warm cache hit %, decode speed at every length, and **grades head / middle / tail archive-ID recall on BOTH cold and warm runs**.
4. **Agent-Turn Prefix Reuse & Warm 2-Stream Long-Context Concurrency:**
   - Cold turn 1 -> same-prefix new messages -> multi-turn continuation TTFT, plus a 2-stream concurrent decode burst over a shared warm long-context prefix.
5. **Quality, Agentic & Accuracy Gates:**
   - **MMLU-1140** deterministic letter-logit gate (57 subjects x 20 test questions, ~50 seconds).
   - **GSM8K Chat** (200 questions at `temperature=0`, adapted from vLLM's Apache-2.0 GSM8K evaluator).
   - **14 Deterministic Goldens** + strict JSON extraction + 8-gram repetition/loop census + determinism hash check.
   - **Agentic Probes:** tool-calling roundtrip, parallel tool calls, strict `json_schema` output, and multimodal vision check (auto-skips cleanly on text-only models).
6. **Live Telemetry & Contention Detection:**
   - 1 Hz `nvidia-smi` power draw, power-limit throttling %, SM clocks, and core temperatures + host CPU % / load / temperature.
   - Polls `/metrics` (`vllm:num_requests_running`) to flag whether background traffic contaminated the run (`CLEAN RUN` vs. `CONTENDED`).

---

## Quickstart

### 1. Prepare Datasets (One-Time)
```bash
# Downloads MMLU-1140 (cais/mmlu, zero pip dependencies needed!)
# and NVIDIA SPEED-Bench (nvidia/SPEED-Bench, requires `pip install datasets pandas tiktoken`):
python3 prepare_data.py

# Or download MMLU-1140 only (works with Python stdlib alone):
python3 prepare_data.py --mmlu
```

### 2. Run a Fast Smoke Check First (~1-2 min)
```bash
# Against a native vLLM server (no Docker, no auth):
./honest-bench.sh --url http://127.0.0.1:8000 --smoke

# Against a vLLM Docker container (auto-detects GPU IDs, serving flags, KV pool size, and image):
./honest-bench.sh --container my-vllm-container --smoke

# With an API key stored in an env var:
export MY_VLLM_KEY="your-key"
./honest-bench.sh --url http://127.0.0.1:8000 --api-key-env MY_VLLM_KEY --smoke
```

### 3. Run Full Benchmark + Compare Against a Baseline
```bash
# Baseline run:
./honest-bench.sh --container my-vllm-container --label baseline

# After applying optimizations, compare directly against the baseline folder:
./honest-bench.sh --container my-vllm-container --label optimized \
  --baseline ./runs/<your-baseline-run-folder>
```

Open `./runs/<run-id>/report.html` in any browser (zero external CDN requests; Print/Save-to-PDF and Copy Markdown/Text built in).

---

## CLI Flags (`./honest-bench.sh --help`)

| Flag | Description |
|---|---|
| `--url URL` | Base URL of live vLLM server (e.g. `http://127.0.0.1:8000`; auto-detected with `--container`) |
| `--container NAME` | Optional Docker container name running vLLM (auto-collects serving flags, safe env vars, KV cache log, GPU IDs, and runs `vllm bench serve` in a matching client container) |
| `--name LABEL` | Friendly display name for report header and folder slug |
| `--label TEXT` | Tag appended to run folder name (e.g. `baseline`, `after-tuning`) |
| `--out-dir DIR` | Output root for benchmark runs (default: `./runs`) |
| `--data-dir DIR` | Dataset directory (default: `./data`) |
| `--api-key-env VAR` | Optional env var containing Bearer API key (omit if server has no auth) |
| `--gpus IDS` | Comma-separated GPU indices for `nvidia-smi` telemetry (auto-detected if omitted) |
| `--tokenizer ID` | Tokenizer path or HF model ID for `vllm bench serve` (auto-detected if omitted) |
| `--hf-cache DIR` | Local HuggingFace hub cache mounted read-only in Docker client mode (default: `~/.cache/huggingface/hub`) |
| `--baseline DIR` | Explicit baseline run directory for green/red delta chips in `report.html` |
| `--no-speedbench` | Skip `vllm bench serve` SPEED-Bench (archetypes, context matrix, prefix reuse, quality, MMLU, GSM8K still run) |
| `--no-mmlu` / `--no-gsm8k` | Skip MMLU-1140 (~1 min) or GSM8K (~4 min) |
| `--skip-vision` | Skip multimodal image probe (also auto-skips on text-only models) |
| `--smoke` | Tiny fast run (16K & 32K matrix, 40 MMLU, 10 GSM8K) to verify setup |

---

## Re-rendering Reports Offline
You can regenerate or re-compare any saved run directory at any time without re-running the benchmark:
```bash
python3 report.py ./runs/<run-dir>
python3 report_html.py ./runs/<run-dir> --baseline ./runs/<baseline-dir> > report.html
```

---

## Upstream Credits & Datasets
- **GSM8K evaluator (`tools/gsm8k_eval_auth.py`):** Adapted from the [vLLM project](https://github.com/vllm-project/vllm) (Apache 2.0), adding optional Bearer auth header support.
- **SPEED-Bench dataset:** Fetched on demand from [`nvidia/SPEED-Bench`](https://huggingface.co/datasets/nvidia/SPEED-Bench) (NVIDIA Corporation, Apache 2.0).
- **MMLU dataset:** Fetched on demand from [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu) (Hendrycks et al., MIT).

## Companion Repositories
- **Model-agnostic NVLink-pair & zero-NVLink pure-PCIe vLLM collectives (`TP2`/`TP4`/`TP8`):** [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm)
- **100% weight-lossless Inkling-2-Mini SM86 / RTX 3090 tuning toolkit (NVLink-agnostic):** [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning)

## License
Apache 2.0.
