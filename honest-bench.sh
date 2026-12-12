#!/usr/bin/env bash
# vllm-honest-bench: end-to-end speed, long-context, prefix-cache, and quality-gate benchmark
# against any live OpenAI-compatible vLLM endpoint (Docker or native Python, any GPU/model).
#
# Measures:
#   1. Warm-up + chat-speed headline
#   2. 3-archetype decode (Code / Technical analysis / Narrative prose) separating engine ms/step
#      from speculative-decoding acceptance rate
#   3. SPEED-Bench via `vllm bench serve` (1K x1/x2/x4, 16K x1, 1,024 output tokens, salted)
#   4. Context-size matrix (16K up to endpoint max window): cold + warm prefix cache + fact recall
#   5. Agent-turn prefix reuse (~13K shared prefix) + warm 2-stream long-context concurrency
#   6. Quality & agentic battery: 14 deterministic goldens, strict JSON, loop census, determinism,
#      tool roundtrip, parallel tools, JSON schema, vision (auto-skips on text-only models)
#   7. MMLU-1140 deterministic letter-logit gate + GSM8K chat (200Q) + live GPU/CPU telemetry
#   8. Text report + self-contained dark/light HTML report with inline SVG charts & baseline diffs
#
# Usage:
#   ./honest-bench.sh --url http://127.0.0.1:8000 [options]
#   ./honest-bench.sh --container my-vllm-container [options]
#
# Options:
#   --url URL               Base URL of vLLM server (e.g. http://127.0.0.1:8000; auto-detected with --container)
#   --container NAME        Optional Docker container running vLLM (auto-reads GPU IDs, flags, KV log, image)
#   --name LABEL            Endpoint display name (default: container name or model basename)
#   --label TEXT            Tag appended to run folder name (e.g. baseline, nvlink-opt)
#   --out-dir DIR           Directory for run outputs (default: ./runs)
#   --data-dir DIR          Directory with mmlu_57x20.jsonl & speedbench-data/ (default: ./data)
#   --api-key-env VAR       Optional env var name containing Bearer API key (omit if server has no auth)
#   --gpus IDS              Comma-separated GPU indices for nvidia-smi telemetry (e.g. 0,1 or 0,1,2,3)
#   --tokenizer ID_OR_PATH  Tokenizer for `vllm bench serve` (default: container snapshot or /v1/models id)
#   --hf-cache DIR          HuggingFace hub cache dir mounted read-only in Docker client mode
#   --baseline DIR          Explicit previous run folder for comparison delta chips in HTML report
#   --no-speedbench         Skip `vllm bench serve` SPEED-Bench steps (still runs archetypes, matrix, quality)
#   --no-mmlu               Skip MMLU-1140 accuracy gate (~1 min)
#   --no-gsm8k              Skip GSM8K chat accuracy gate (~4 min)
#   --skip-vision           Skip multimodal vision probe (also auto-skips on text-only models)
#   --smoke                 Fast tiny run (16K/32K matrix, 40 MMLU, 10 GSM8K) to verify setup
set -uo pipefail
umask 077
HERE=$(cd "$(dirname "$0")" && pwd)

BASE_URL=""
CONTAINER=""
EP_NAME=""
LABEL=""
OUT_ROOT="$HERE/runs"
DATA_DIR="$HERE/data"
API_KEY_ENV=""
GPU_IDS=""
TOKENIZER=""
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub"
BASELINE=""
RUN_SB=1
RUN_MMLU=1
RUN_GSM=1
SKIP_VISION=0
SMOKE=0

while [ $# -gt 0 ]; do
  case $1 in
    --url) BASE_URL="${2%/}"; shift 2 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --name) EP_NAME="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    --out-dir) OUT_ROOT="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --api-key-env) API_KEY_ENV="$2"; shift 2 ;;
    --gpus) GPU_IDS="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --hf-cache) HF_CACHE="$2"; shift 2 ;;
    --baseline) BASELINE="$2"; shift 2 ;;
    --no-speedbench) RUN_SB=0; shift ;;
    --no-mmlu) RUN_MMLU=0; shift ;;
    --no-gsm8k) RUN_GSM=0; shift ;;
    --skip-vision) SKIP_VISION=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

[ -n "$BASE_URL" ] || [ -n "$CONTAINER" ] || {
  echo "error: specify --url http://HOST:PORT and/or --container NAME (see --help)" >&2
  exit 2
}

STAMP=$(date -u +%Y%m%dT%H%M%SZ)

# Optional Bearer API key
KEY=""
if [ -n "$API_KEY_ENV" ]; then
  KEY="${!API_KEY_ENV:-}"
  [ -n "$KEY" ] || { echo "error: env var $API_KEY_ENV is unset or empty" >&2; exit 1; }
elif [ -n "${VLLM_API_KEY:-}" ]; then
  KEY="$VLLM_API_KEY"
elif [ -n "${OPENAI_API_KEY:-}" ]; then
  KEY="$OPENAI_API_KEY"
fi

mkdir -p "$HERE/tmp" "$OUT_ROOT"; chmod 700 "$HERE/tmp"
ENVF=$(mktemp "$HERE/tmp/env.XXXXXX")
if [ -n "$KEY" ]; then
  printf 'OPENAI_API_KEY=%s\nVLLM_API_KEY=%s\n' "$KEY" "$KEY" > "$ENVF"
else
  : > "$ENVF"
fi

TELPID=""
HOSTPID=""
cleanup() {
  rm -f "$ENVF"
  [ -n "$TELPID" ] && kill "$TELPID" 2>/dev/null || true
  [ -n "$HOSTPID" ] && kill "$HOSTPID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Optional Docker inspection
IMAGE=""
OVERLAY=""
OVERLAY_DEST=""
SERVE_ARGS="[]"
SAFE_ENV="[]"
KV_LINE=""
CONT_STARTED=""
SNAP=""

if [ -n "$CONTAINER" ]; then
  docker inspect "$CONTAINER" >/dev/null 2>&1 || { echo "error: docker container '$CONTAINER' not found" >&2; exit 1; }
  arg_of() {
    docker inspect -f '{{json .Args}}' "$CONTAINER" | python3 -c "import json,sys;a=json.load(sys.stdin);f=sys.argv[1];print(a[a.index(f)+1] if f in a else '')" "$1"
  }
  if [ -z "$BASE_URL" ]; then
    chost=$(arg_of --host); [ -z "$chost" ] || [ "$chost" = "0.0.0.0" ] && chost="127.0.0.1"
    cport=$(arg_of --port); [ -z "$cport" ] && cport="8000"
    BASE_URL="http://$chost:$cport"
  fi
  SNAP=$(docker inspect -f '{{json .Args}}' "$CONTAINER" | python3 -c "import json,sys;print(next((x for x in json.load(sys.stdin) if '/snapshots/' in x),''))")
  IMAGE=$(docker inspect -f '{{.Config.Image}}' "$CONTAINER")
  OVERLAY_INFO=$(docker inspect -f '{{range .Mounts}}{{if eq (index (split .Destination "/dist-packages/vllm") 1) ""}}{{if ne .Destination "/dist-packages/vllm"}}{{.Source}}|{{.Destination}}{{end}}{{end}}{{end}}' "$CONTAINER" 2>/dev/null || true)
  if [ -z "$OVERLAY_INFO" ]; then
    OVERLAY_INFO=$(docker inspect -f '{{json .Mounts}}' "$CONTAINER" | python3 -c "import json,sys; ms=json.load(sys.stdin); m=next((x for x in ms if x.get('Destination','').endswith('/vllm')), None); print(f\"{m['Source']}|{m['Destination']}\" if m else '')")
  fi
  OVERLAY="${OVERLAY_INFO%%|*}"
  OVERLAY_DEST="${OVERLAY_INFO#*|}"
  [ "$OVERLAY_DEST" = "$OVERLAY" ] && OVERLAY_DEST=""
  if [ -z "$GPU_IDS" ]; then
    uuids=$(docker inspect -f '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' "$CONTAINER")
    if [ -n "$uuids" ] && command -v nvidia-smi >/dev/null 2>&1; then
      GPU_IDS=$(for u in $uuids; do nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="$u" '$2==u{print $1}'; done | sort -n | paste -sd,)
    fi
  fi
  SERVE_ARGS=$(docker inspect -f '{{json .Args}}' "$CONTAINER")
  SAFE_ENV=$(docker inspect -f '{{json .Config.Env}}' "$CONTAINER" | python3 -c "import json,sys,re; skip=('VLLM_BUILD_','VLLM_USAGE_','VLLM_IMAGE_','VLLM_ENABLE_CUDA_COMPAT','VLLM_CUDA_COMPAT','CUDA_VERSION','CUDA_HOME','CUDA_DRIVER'); print(json.dumps([x for x in json.load(sys.stdin) if re.match(r'^(VLLM_|NCCL_|INKLING|HOSTAR|CEAR|PCIE)', x) and not x.startswith(skip) and 'KEY' not in x and 'TOKEN' not in x]))")
  KV_LINE=$(docker logs "$CONTAINER" 2>&1 | grep -o 'GPU KV cache size: [0-9,]* tokens' | tail -1 || true)
  CONT_STARTED=$(docker inspect -f '{{.State.StartedAt}}' "$CONTAINER")
fi

# Fallback GPU auto-detection
if [ -z "$GPU_IDS" ] && command -v nvidia-smi >/dev/null 2>&1; then
  GPU_IDS=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)
fi

# Probe /v1/models to confirm live endpoint & model id
AUTH_HDR=()
[ -n "$KEY" ] && AUTH_HDR=(-H "Authorization: Bearer $KEY")
MODELS_JSON=$(curl -fsS -m 20 "${AUTH_HDR[@]}" "$BASE_URL/v1/models") || {
  echo "error: could not reach $BASE_URL/v1/models (check --url and --api-key-env)" >&2
  exit 1
}
SERVED=$(echo "$MODELS_JSON" | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])")
[ -z "$TOKENIZER" ] && TOKENIZER="${SNAP:-$SERVED}"
[ -z "$EP_NAME" ] && EP_NAME="${CONTAINER:-$(echo "$SERVED" | sed 's#.*/##' | tr -c 'A-Za-z0-9._-' '-')}"
EP_SLUG=$(echo "$EP_NAME" | tr 'A-Z' 'a-z' | sed 's/[^a-z0-9._-]/-/g; s/-\+/-/g; s/^-//; s/-$//')
MOD_SLUG=$(echo "$SERVED" | sed 's#.*/##' | tr 'A-Z' 'a-z' | sed 's/[^a-z0-9._-]/-/g; s/-\+/-/g; s/^-//; s/-$//')
RUN_ID="${EP_SLUG}-${MOD_SLUG}${LABEL:+-$LABEL}$([ "$SMOKE" = 1 ] && echo -smoke)-$STAMP"
RUN_DIR="$OUT_ROOT/$RUN_ID"
mkdir -p "$RUN_DIR/bench" "$RUN_DIR/gsm8k" "$RUN_DIR/mmlu"

# Ensure pandas is available for `vllm bench serve --dataset-name speed_bench` in Docker mode
if [ -n "$IMAGE" ] && [ "$RUN_SB" = 1 ] && [ ! -d "$HERE/deps/pandas" ]; then
  mkdir -p "$HERE/deps"
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$HERE/deps:/deps" --entrypoint python3 \
    "$IMAGE" -m pip install -q --no-deps --target /deps pandas pytz tzdata 2>/dev/null || true
fi

echo "== $EP_NAME: $BASE_URL (model=$SERVED, cards=${GPU_IDS:-none}) -> $RUN_DIR"

cat > "$RUN_DIR/run-config.txt" <<EOF
run_id=$RUN_ID
endpoint=$EP_SLUG
container=${CONTAINER:-native}
base_url=$BASE_URL
image=${IMAGE:-native}
vllm_overlay=${OVERLAY:-none}
snapshot=$TOKENIZER
cards=${GPU_IDS:-none}
smoke=$SMOKE
speedbench=$RUN_SB
gsm8k=$RUN_GSM
mmlu=$RUN_MMLU
concurrent_with=none
started=$(date -Is)
serve_args=$SERVE_ARGS
serve_env=$SAFE_ENV
kv_cache_line=$KV_LINE
container_started=$CONT_STARTED
EOF

{
  [ -f /etc/os-release ] && . /etc/os-release || PRETTY_NAME="$(uname -s)"
  echo "cpu=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1)"
  echo "threads=$(nproc 2>/dev/null || echo '?')"
  echo "mem_total_gib=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}' || echo '?')"
  echo "os=${PRETTY_NAME:-Linux}"
  echo "kernel=$(uname -r)"
  echo "board=$(cat /sys/class/dmi/id/board_name 2>/dev/null || true)"
  echo "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo 'none')"
} > "$RUN_DIR/host.txt"

hw() {
  {
    echo "captured=$(date -Is)"; uname -r
    if [ -n "$GPU_IDS" ] && command -v nvidia-smi >/dev/null 2>&1; then
      echo; echo "[nvidia-smi]"
      nvidia-smi -i "$GPU_IDS" --query-gpu=index,name,uuid,driver_version,pstate,pcie.link.gen.gpucurrent,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,memory.total,memory.used,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,utilization.gpu --format=csv 2>&1
      echo; echo "[topology]"; nvidia-smi topo -m 2>&1
    fi
    if [ -n "$CONTAINER" ]; then
      echo; echo "[container]"; docker inspect -f '{{.Name}} image={{.Config.Image}} status={{.State.Status}} started={{.State.StartedAt}}' "$CONTAINER"
      echo; echo "[vllm version in container]"; docker exec "$CONTAINER" python3 -c "import vllm;print(vllm.__version__)" 2>&1
    elif command -v python3 >/dev/null 2>&1; then
      echo; echo "[vllm version]"; python3 -c "import vllm;print(vllm.__version__)" 2>&1 || true
    fi
  } > "$RUN_DIR/hardware-$1.txt"
  curl -s -m 20 "${AUTH_HDR[@]}" "$BASE_URL/v1/models" > "$RUN_DIR/models-$1.json" || true
  curl -s -m 20 "$BASE_URL/metrics" > "$RUN_DIR/metrics-$1.prom" || true
}
hw before

if [ -n "$GPU_IDS" ] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -i "$GPU_IDS" --query-gpu=timestamp,index,temperature.gpu,temperature.memory,power.draw,power.limit,clocks.sm,clocks_throttle_reasons.active,utilization.gpu --format=csv -l 1 > "$RUN_DIR/gpu-telemetry.csv" 2>&1 &
  TELPID=$!
fi

python3 -I - "$RUN_DIR/host-samples.csv" <<'PY' &
import glob, os, sys, time
f = open(sys.argv[1], "w", buffering=1)
f.write("time,cpu_busy_pct,load1,tctl_c\n")

def stat():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
    return sum(v), v[3] + v[4]

def find_cpu_temp_path():
    for name_p in sorted(glob.glob("/sys/class/hwmon/hwmon*/name")):
        try:
            nm = open(name_p).read().strip().lower()
        except OSError:
            continue
        if nm in ("k10temp", "coretemp", "zenpower", "cpu_thermal"):
            base = os.path.dirname(name_p)
            cand = os.path.join(base, "temp1_input")
            if os.path.exists(cand):
                return cand
    return None

tpath = find_cpu_temp_path()
p = stat()
while True:
    time.sleep(1)
    c = stat()
    busy = 100 * (1 - (c[1] - p[1]) / max(1, c[0] - p[0]))
    p = c
    t = ""
    if tpath:
        try:
            t = f"{int(open(tpath).read().strip()) / 1000.0:.1f}"
        except Exception:
            pass
    load1 = open("/proc/loadavg").read().split()[0]
    f.write(f"{time.time():.0f},{busy:.1f},{load1},{t}\n")
PY
HOSTPID=$!

export WB_IMAGE="$IMAGE" WB_OVERLAY="$OVERLAY" WB_OVERLAY_DEST="$OVERLAY_DEST" \
       WB_ENVF="$ENVF" WB_RUN_DIR="$RUN_DIR" WB_HERE="$HERE" \
       WB_DATA_DIR="$DATA_DIR" WB_HF_CACHE="$HF_CACHE"

SB_FLAGS=()
[ "$SMOKE" = 1 ] && SB_FLAGS+=(--smoke)
[ "$RUN_SB" = 0 ] && SB_FLAGS+=(--no-speedbench)
[ "$SKIP_VISION" = 1 ] && SB_FLAGS+=(--skip-vision)

GATE_FAIL=0
SB_RC=0
MMLU_RC=0
GSM_RC=0
REP_RC=0
HTML_RC=0

python3 -I "$HERE/speedbench.py" \
  --base "$BASE_URL" \
  --tokenizer "$TOKENIZER" \
  --out "$RUN_DIR" \
  --data "$DATA_DIR/speedbench-data" \
  "${SB_FLAGS[@]}" \
  > "$RUN_DIR/speedbench.log" 2>&1
SB_RC=$?
echo "   speed & quality battery exit $SB_RC"
[ "$SB_RC" -ne 0 ] && GATE_FAIL=1

if [ "$RUN_MMLU" = 1 ]; then
  if [ -f "$DATA_DIR/mmlu_57x20.jsonl" ]; then
    NM=1140; [ "$SMOKE" = 1 ] && NM=40
    python3 -I "$HERE/mmlu_eval.py" \
      --base "$BASE_URL" --model "$SERVED" \
      --data "$DATA_DIR/mmlu_57x20.jsonl" --out "$RUN_DIR/mmlu/mmlu.json" \
      --n "$NM" --workers 4 \
      > "$RUN_DIR/mmlu/mmlu.log" 2>&1
    MMLU_RC=$?
    echo "   MMLU-$NM exit $MMLU_RC"
    [ "$MMLU_RC" -ne 0 ] && GATE_FAIL=1
  else
    echo "   MMLU skipped ($DATA_DIR/mmlu_57x20.jsonl not found; run 'python3 prepare_data.py --mmlu')"
  fi
fi

if [ "$RUN_GSM" = 1 ]; then
  NQ=200; [ "$SMOKE" = 1 ] && NQ=10
  GSM_HOST="${BASE_URL%:*}"
  GSM_PORT="${BASE_URL##*:}"
  if [ "$GSM_HOST" = "$BASE_URL" ]; then
    GSM_PORT="80"
  fi
  bash "$HERE/client.sh" python3 /work/tools/gsm8k_eval_auth.py \
    --host "$GSM_HOST" --port "$GSM_PORT" --model "$SERVED" \
    --use-chat-completions --max-tokens 4096 --temperature 0 \
    --num-questions "$NQ" --max-concurrency 16 \
    > "$RUN_DIR/gsm8k/gsm8k-chat.log" 2>&1
  GSM_RC=$?
  echo "   GSM8K-$NQ exit $GSM_RC"
  [ "$GSM_RC" -ne 0 ] && GATE_FAIL=1
fi

[ -n "$TELPID" ] && kill "$TELPID" 2>/dev/null || true
[ -n "$HOSTPID" ] && kill "$HOSTPID" 2>/dev/null || true
wait "$TELPID" "$HOSTPID" 2>/dev/null || true
TELPID=""; HOSTPID=""

hw after
echo "ended=$(date -Is)" >> "$RUN_DIR/run-config.txt"

python3 -I "$HERE/report.py" --check "$RUN_DIR" > "$RUN_DIR/report.txt" 2> "$RUN_DIR/report.stderr"
REP_RC=$?
[ "$REP_RC" -ne 0 ] && GATE_FAIL=1
python3 -I "$HERE/report_html.py" --check "$RUN_DIR" ${BASELINE:+--baseline "$BASELINE"} > "$RUN_DIR/report.html" 2>> "$RUN_DIR/report.stderr"
HTML_RC=$?
[ "$HTML_RC" -ne 0 ] && GATE_FAIL=1

echo
cat "$RUN_DIR/report.txt" 2>/dev/null
echo "HTML report: $RUN_DIR/report.html"
if [ "$GATE_FAIL" -ne 0 ]; then
  echo "QUALITY/EVAL GATE FAILED (speedbench=$SB_RC, mmlu=$MMLU_RC, gsm8k=$GSM_RC, report=$REP_RC, html=$HTML_RC)" >&2
  exit 1
fi
