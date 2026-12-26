#!/usr/bin/env bash
# Watchdog for the short Dec 26b 777M SFT continuation.
# Does not touch pretrain checkpoints, teapot-SmolLM2-135M-2191bc,
# teapot-777m-sft-dec25b, teapot-777m-sft-dec26a, sft_100031934tok,
# or sft_125014268tok.
set -u
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
unset TORCH_COMPILE
LOG=logs/777m_dedicated_sft_dec26b.log
TRAIN_PID_FILE=logs/777m_dedicated_sft_dec26b.pid
WATCHDOG_PID_FILE=logs/777m_dedicated_sft_dec26b.watchdog.pid
PYTHON=/home/zclarke/ml_env/bin/python3
mkdir -p logs
echo $$ > "$WATCHDOG_PID_FILE"
MAX=5
attempt=1
while [ "$attempt" -le "$MAX" ]; do
  echo "[watchdog] attempt ${attempt}/${MAX} $(date --iso-8601=seconds)" | tee -a "$LOG"
  "$PYTHON" -u recipes/train_777m_sft_dec26b.py >>"$LOG" 2>&1 &
  pid=$!
  echo "$pid" > "$TRAIN_PID_FILE"
  echo "[watchdog] train pid $pid" | tee -a "$LOG"
  set +e
  wait "$pid"
  status=$?
  set -e
  echo "[watchdog] train exited ${status} attempt ${attempt}/${MAX} $(date --iso-8601=seconds)" | tee -a "$LOG"
  if [ "$status" -eq 0 ]; then
    exit 0
  fi
  if [ "$status" -eq 2 ] || grep -q "ROLLBACK STOP" "$LOG"; then
    echo "[watchdog] rollback stop; not retrying. Best checkpoint kept." | tee -a "$LOG"
    exit 0
  fi
  if grep -q "Saved final weights" "$LOG"; then
    echo "[watchdog] train finished; not retrying teardown crash ${status}" | tee -a "$LOG"
    exit 0
  fi
  attempt=$((attempt + 1))
  if [ "$attempt" -le "$MAX" ]; then
    sleep 30
  fi
done
echo "[watchdog] gave up after ${MAX} attempts $(date --iso-8601=seconds)" | tee -a "$LOG"
exit 1
