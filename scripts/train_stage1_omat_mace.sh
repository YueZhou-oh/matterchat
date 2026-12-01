#!/usr/bin/env bash
set -o pipefail

HF_ENDPOINT=https://hf-mirror.com
CONFIG="${1:-config/train_stage1_omat_mace.yaml}"
shift || true

OUTPUT_DIR="$(python - "$CONFIG" <<'PY'
import sys, yaml
with open(sys.argv[1], "r") as f:
    cfg = yaml.safe_load(f)
print(cfg["output_dir"])
PY
)"

mkdir -p "$OUTPUT_DIR/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
CONSOLE_LOG="$OUTPUT_DIR/logs/console_${STAMP}.log"
NPU_LOG="$OUTPUT_DIR/logs/npu_smi_continuous_${STAMP}.log"
NPU_INTERVAL="${NPU_MONITOR_INTERVAL:-30}"

MONITOR_PID=""
if command -v npu-smi >/dev/null 2>&1; then
    python tools/npu_monitor.py \
        --output "$NPU_LOG" \
        --interval "$NPU_INTERVAL" &
    MONITOR_PID=$!
fi

cleanup() {
    if [[ -n "$MONITOR_PID" ]]; then
        kill "$MONITOR_PID" >/dev/null 2>&1 || true
        wait "$MONITOR_PID" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT INT TERM

echo "[MatterChat] config=$CONFIG"
echo "[MatterChat] output_dir=$OUTPUT_DIR"
echo "[MatterChat] console_log=$CONSOLE_LOG"
echo "[MatterChat] npu_log=$NPU_LOG"

python training_code/train_matterchat_stage1.py --config "$CONFIG" "$@" 2>&1 | tee -a "$CONSOLE_LOG"
STATUS=${PIPESTATUS[0]}
exit "$STATUS"
