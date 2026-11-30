#!/usr/bin/env bash
# 5-try watchdog for user-turn instruction continuation from 567305. Does not launch train.py.
# Separate log so 567305 VAL_REPORTs are not mistaken for this run.
set -u
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
unset TORCH_COMPILE
LOG=logs/clean_sft_userinstr.log
TRAIN_PID_FILE=logs/clean_sft_userinstr.pid
WATCHDOG_PID_FILE=logs/clean_sft_userinstr.watchdog.pid
PYTHON=/home/zclarke/ml_env/bin/python3
mkdir -p logs
echo $$ > "$WATCHDOG_PID_FILE"
MAX=5
attempt=1
while [ "$attempt" -le "$MAX" ]; do
  echo "[watchdog] attempt ${attempt}/${MAX} $(date --iso-8601=seconds)" | tee -a "$LOG"
  "$PYTHON" -u train_clean_sft.py >>"$LOG" 2>&1 &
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
  # 9d0312 / a5c415 finished train+eval then SIGABRT (134) on teardown; do not fresh-restart.
  if grep -q "VAL_REPORT  sft_end" "$LOG" && grep -q "Saved final weights" "$LOG"; then
    echo "[watchdog] train finished; not retrying teardown crash ${status}" | tee -a "$LOG"
    exit 0
  fi
  attempt=$((attempt + 1))
  if [ "$attempt" -le "$MAX" ]; then
    sleep 15
  fi
done
echo "[watchdog] gave up after ${MAX} attempts $(date --iso-8601=seconds)" | tee -a "$LOG"
exit 1
