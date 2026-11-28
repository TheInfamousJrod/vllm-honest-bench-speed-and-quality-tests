#!/usr/bin/env python3
"""Download and prepare open datasets for vllm-honest-bench:
  1. MMLU-1140 (cais/mmlu: 57 subjects x 20 test questions = 1,140 rows -> data/mmlu_57x20.jsonl)
     Uses `datasets` if installed, or zero-dependency HuggingFace Datasets Server HTTP fallback!
  2. SPEED-Bench (nvidia/SPEED-Bench: throughput_1k & throughput_16k -> data/speedbench-data/)
     Uses NVIDIA's official prepare.py from https://huggingface.co/datasets/nvidia/SPEED-Bench.

Usage:
  python3 prepare_data.py              # prepares both MMLU-1140 and SPEED-Bench
  python3 prepare_data.py --mmlu       # prepares MMLU-1140 only (zero pip deps required!)
  python3 prepare_data.py --speedbench # prepares SPEED-Bench throughput_1k + throughput_16k
"""
import argparse
import json
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

MMLU_SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics", "clinical_knowledge",
    "college_biology", "college_chemistry", "college_computer_science", "college_mathematics",
    "college_medicine", "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics", "formal_logic",
    "global_facts", "high_school_biology", "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography", "high_school_government_and_politics",
    "high_school_macroeconomics", "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology", "high_school_statistics",
    "high_school_us_history", "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies", "machine_learning", "management",
    "marketing", "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios",
    "nutrition", "philosophy", "prehistory", "professional_accounting", "professional_law",
    "professional_medicine", "professional_psychology", "public_relations", "security_studies",
    "sociology", "us_foreign_policy", "virology", "world_religions",
]


def prepare_mmlu(out_path: Path, per_subject: int = 20) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        from datasets import load_dataset
        print("Downloading cais/mmlu (all/test) via HuggingFace `datasets`...", flush=True)
        ds = load_dataset("cais/mmlu", "all", split="test")
        counts = {}
        by_subj = {}
        for item in ds:
            s = item["subject"]
            if counts.get(s, 0) < per_subject:
                by_subj.setdefault(s, []).append({
                    "subject": s,
                    "question": item["question"],
                    "choices": list(item["choices"]),
                    "answer": int(item["answer"]),
                })
                counts[s] = counts.get(s, 0) + 1
        for s in sorted(by_subj):
            rows.extend(by_subj[s])
    except ImportError:
        print("`datasets` not installed; downloading cais/mmlu via HuggingFace Datasets Server API...", flush=True)
        for idx, subj in enumerate(MMLU_SUBJECTS, 1):
            qs = urllib.parse.urlencode({
                "dataset": "cais/mmlu", "config": subj, "split": "test",
                "offset": 0, "length": per_subject,
            })
            url = f"https://datasets-server.huggingface.co/rows?{qs}"
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = json.load(resp)
            for entry in data.get("rows", [])[:per_subject]:
                r = entry["row"]
                rows.append({
                    "subject": subj,
                    "question": r["question"],
                    "choices": list(r["choices"]),
                    "answer": int(r["answer"]),
                })
            if idx % 10 == 0 or idx == len(MMLU_SUBJECTS):
                print(f"  fetched {idx}/{len(MMLU_SUBJECTS)} subjects ({len(rows)} rows)", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} MMLU questions -> {out_path}", flush=True)


def prepare_speedbench(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for mod in ("datasets", "pandas", "tiktoken"):
        try:
            __import__(mod)
        except ImportError:
            raise SystemExit(
                f"SPEED-Bench preparation requires `{mod}`. Install with:\n"
                "  pip install datasets pandas tiktoken\n"
                "Or run honest-bench.sh with --no-speedbench (archetypes, context matrix, MMLU, GSM8K still run!)."
            )

    urls = [
        "https://huggingface.co/datasets/nvidia/SPEED-Bench/resolve/main/prepare.py",
        "https://raw.githubusercontent.com/NVIDIA-NeMo/Skills/refs/heads/main/nemo_skills/dataset/speed-bench/prepare.py",
    ]
    with tempfile.TemporaryDirectory() as td:
        prep = Path(td) / "prepare.py"
        last_err = None
        for url in urls:
            try:
                print(f"Fetching NVIDIA SPEED-Bench official prepare.py from {url}...", flush=True)
                urllib.request.urlretrieve(url, prep)
                last_err = None
                break
            except Exception as e:
                last_err = e
        if last_err is not None:
            raise SystemExit(f"Failed to download NVIDIA SPEED-Bench prepare.py: {last_err}")
        for cfg in ("throughput_1k", "throughput_16k"):
            print(f"Preparing nvidia/SPEED-Bench config={cfg}...", flush=True)
            subprocess.run([sys.executable, str(prep), "--config", cfg, "--output_dir", str(out_dir)], check=True)
    print(f"SPEED-Bench datasets ready in {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Download open datasets for vllm-honest-bench.")
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--mmlu", action="store_true", help="Prepare MMLU-1140 (57 subjects x 20)")
    ap.add_argument("--speedbench", action="store_true", help="Prepare nvidia/SPEED-Bench throughput_1k & 16k")
    args = ap.parse_args()

    do_all = not (args.mmlu or args.speedbench)
    if do_all or args.mmlu:
        prepare_mmlu(args.data_dir / "mmlu_57x20.jsonl")
    if do_all or args.speedbench:
        prepare_speedbench(args.data_dir / "speedbench-data")


if __name__ == "__main__":
    main()
