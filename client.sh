#!/usr/bin/env bash
# Dual-mode client runner for `vllm bench serve` and `tools/gsm8k_eval_auth.py`:
#   - Docker mode (WB_IMAGE set): runs inside a throwaway container matching the endpoint image & overlay
#   - Native mode (WB_IMAGE empty): translates /work/* paths and executes directly on the host
set -u
ENTRY=$1; shift

if [ -n "${WB_IMAGE:-}" ]; then
  OV=()
  if [ -n "${WB_OVERLAY:-}" ] && [ -n "${WB_OVERLAY_DEST:-}" ]; then
    OV=(-v "$WB_OVERLAY:$WB_OVERLAY_DEST:ro")
  fi
  HFM=()
  if [ -n "${WB_HF_CACHE:-}" ] && [ -d "${WB_HF_CACHE}" ]; then
    HFM=(-v "$WB_HF_CACHE:$WB_HF_CACHE:ro")
  fi
  DEPM=()
  if [ -d "$WB_HERE/deps" ]; then
    DEPM=(-v "$WB_HERE/deps:/deps:ro" -e PYTHONPATH=/deps)
  fi
  mkdir -p "$WB_HERE/tmp/home" "$WB_DATA_DIR"
  exec docker run --rm --network host --user "$(id -u):$(id -g)" \
    -e HOME=/work/home -e TMPDIR=/work/home --env-file "$WB_ENVF" \
    "${HFM[@]}" "${OV[@]}" "${DEPM[@]}" \
    -v "$WB_DATA_DIR:/work/data:ro" \
    -v "$WB_HERE/tools:/work/tools:ro" \
    -v "$WB_RUN_DIR:/work/out" \
    -v "$WB_HERE/tmp/home:/work/home" \
    --entrypoint "$ENTRY" "$WB_IMAGE" "$@"
else
  # Native host execution: source optional env file and rewrite /work/* paths to host paths
  if [ -f "${WB_ENVF:-}" ]; then
    set -a; . "$WB_ENVF"; set +a
  fi
  ARGS=()
  for a in "$@"; do
    case "$a" in
      /work/data*)  a="${WB_DATA_DIR}${a#/work/data}" ;;
      /work/tools*) a="${WB_HERE}/tools${a#/work/tools}" ;;
      /work/out*)   a="${WB_RUN_DIR}${a#/work/out}" ;;
    esac
    ARGS+=("$a")
  done
  exec "$ENTRY" "${ARGS[@]}"
fi
