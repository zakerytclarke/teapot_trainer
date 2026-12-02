#!/usr/bin/env bash
# 5-try watchdog for the ~777M / 28.7B teapot pretrain. CUDA 0 only.
# Does not launch the live 2191bc train.py snapshot.
set -u
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
unset TORCH_COMPILE
LOG=logs/777m_pretrain.log
TRAIN_PID_FILE=logs/777m_pretrain.pid
WATCHDOG_PID_FILE=logs/777m_pretrain.watchdog.pid
PYTHON=/home/zclarke/ml_env/bin/python3
mkdir -p logs
echo $$ > "$WATCHDOG_PID_FILE"
MAX=5
attempt=1
while [ "$attempt" -le "$MAX" ]; do
  echo "[watchdog] attempt ${attempt}/${MAX} $(date --iso-8601=seconds)" | tee -a "$LOG"
  "$PYTHON" -u train.py >>"$LOG" 2>&1 &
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
  if grep -q "Saved final weights" "$LOG" && grep -q "finished pretrain\|pretrain complete\|Training complete" "$LOG"; then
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
