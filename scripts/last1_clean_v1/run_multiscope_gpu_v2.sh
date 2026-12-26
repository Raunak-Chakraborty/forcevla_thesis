#!/usr/bin/env bash
# One-step ForceVLA last-1 GPU qualification, either action or all3.
# Examples: bash run_multiscope_gpu_v2.sh all3 2
#           bash run_multiscope_gpu_v2.sh action 4
set -Eeuo pipefail

MONITOR_PID=""
finish() {
  rc=$?
  if [[ -n "$MONITOR_PID" ]]; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
  fi
  echo "EXIT_CODE=$rc"
  printf '%0.s#' {1..100}; echo
}
trap finish EXIT

SCOPE="${1:-}"
BATCH="${2:-}"
case "$SCOPE/$BATCH" in
  all3/2|action/2|action/4|action/8) ;;
  *) echo 'USAGE: run_multiscope_gpu_v2.sh all3 2 | action 2|4|8'; exit 2 ;;
esac

ROOT="/home/ktt_rc/robotics_thesis/forcevla_lab"
WT="$ROOT/worktrees/forcevla_last1_action_v1"
DEST="$WT/scripts/last1_clean_v1"
OUT="$ROOT/logs/last1_clean_v1/qualification/multiscope_v2"
SCRIPT="$DEST/last1_multiscope_realstep_v2.py"
COMPACT="$DEST/last1_multiscope_compact_v2.py"
PY="$HOME/miniforge3/envs/forcevla_lab_tf_test/bin/python"
LOCK="$ROOT/logs/lora_batch4_qualification_v1/.gpu_qualification.lock"
DATA="/mnt/robotics_ssd/ktt_rc_robotics_thesis/dataset"
REPORT="$OUT/evidence/${SCOPE}_b${BATCH}_one_real_update_v2.json"

[[ -x "$PY" && -s "$SCRIPT" && -s "$COMPACT" ]]
[[ -f "$DATA/forcevla_lerobot_language_v2_25d_train/meta/info.json" ]]
mountpoint -q /mnt/robotics_ssd
[[ "$(git -C "$WT" rev-parse HEAD)" = 'f56002ffdbfcaca0300b710330ad4c5c3bddd374' ]]
[[ "$(git -C "$WT" branch --show-current)" = 'thesis/forcevla-last1-action-v1' ]]
git -C "$WT" diff --quiet
git -C "$WT" diff --cached --quiet
[[ ! -e "$REPORT" ]]
mkdir -p "$OUT/logs" "$OUT/evidence"

export PYTHONPATH="$DEST:$WT/src:$ROOT/ForceVLA_thesis/lerobot:$ROOT/ForceVLA_thesis/dlimp:$ROOT/scripts"
export HF_LEROBOT_HOME="$DATA"
export HF_DATASETS_CACHE="$DATA/.forcevla_hf_datasets_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1

echo '===== CPU CONTRACT FOR THIS SCOPE/BATCH ====='
CPU_LOG="$(mktemp "$OUT/logs/contract_${SCOPE}_b${BATCH}_XXXXXXXX.log")"
if ! env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' \
  timeout 360s "$PY" -u "$SCRIPT" \
  --stage contract --scope "$SCOPE" --batch "$BATCH" --output "$REPORT" \
  >"$CPU_LOG" 2>&1; then
  echo 'CPU_CONTRACT=FAILED'; tail -n 40 "$CPU_LOG"; echo "CPU_LOG=$CPU_LOG"; exit 1
fi
grep -qx 'MULTISCOPE_CONTRACT=PASS' "$CPU_LOG"
grep -qx "COMPACT_TRAINABLE_ELEMENTS=$(if [[ "$SCOPE" = all3 ]]; then echo 206773620; else echo 81429540; fi)" "$CPU_LOG"
echo "CPU_CONTRACT=PASS SCOPE=$SCOPE BATCH=$BATCH"
echo "CPU_LOG=$CPU_LOG"

echo '===== GPU LOCK AND FREE MEMORY ====='
exec 9>"$LOCK"
flock -n 9 || { echo GPU_LOCK_BUSY=YES; exit 1; }
mapfile -t GPU_LINES < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
[[ "${#GPU_LINES[@]}" -eq 2 ]]
for i in 0 1; do
  IFS=',' read -r INDEX FREE <<< "${GPU_LINES[$i]}"
  INDEX="${INDEX//[[:space:]]/}"
  FREE="${FREE//[[:space:]]/}"
  [[ "$INDEX" =~ ^[0-9]+$ && "$FREE" =~ ^[0-9]+$ ]]
  [[ "$INDEX" -eq "$i" && "$FREE" -ge 20000 ]]
  echo "GPU_${INDEX}_FREE_MIB=$FREE"
done

LOG="$(mktemp "$OUT/logs/gpu_${SCOPE}_b${BATCH}_XXXXXXXX.log")"
CSV="$(mktemp "$OUT/logs/gpu_memory_${SCOPE}_b${BATCH}_XXXXXXXX.csv")"
echo "GPU_LOG=$LOG"
echo "GPU_MEMORY_CSV=$CSV"
(
  while true; do
    nvidia-smi --query-gpu=timestamp,index,memory.used,memory.free \
      --format=csv,noheader,nounits >> "$CSV" || break
    sleep 0.5
  done
) &
MONITOR_PID=$!

echo "===== ONE REAL GPU UPDATE: SCOPE=$SCOPE BATCH=$BATCH ====="
echo 'INITIALIZATION=ORIGINAL_PI0_AND_RANDOM_FORCE_MODULES'
echo 'LORA=NONE UPDATES=1 CHECKPOINT_SAVED=NO'
if timeout --signal=TERM --kill-after=30s 2400s \
  env -u JAX_PLATFORMS -u JAX_PLATFORM_NAME CUDA_VISIBLE_DEVICES=0,1 \
  "$PY" -u "$SCRIPT" --stage gpu --scope "$SCOPE" --batch "$BATCH" \
  --output "$REPORT" > "$LOG" 2>&1; then
  if ! grep -qx 'MULTISCOPE_REAL_UPDATE=PASS' "$LOG"; then
    echo 'GPU_SUCCESS_MARKER_MISSING'; tail -n 60 "$LOG"; exit 1
  fi
  [[ -s "$REPORT" ]]
else
  rc=$?
  echo "GPU_TEST=FAILED CODE=$rc"
  tail -n 70 "$LOG"
  echo "FULL_LOG=$LOG"
  echo "GPU_MEMORY_CSV=$CSV"
  exit "$rc"
fi
kill "$MONITOR_PID" 2>/dev/null || true
wait "$MONITOR_PID" 2>/dev/null || true
MONITOR_PID=''

echo '===== TRAINING METRICS ====='
grep -E '^(REAL_TRAIN_BATCH|PRETRAINED_PI0_CHECKPOINT_LOAD|COMPACT_ADAM_ELEMENTS|REAL_TRAINING_GRADIENTS|ONE_REAL_OPTIMIZER_UPDATE|METRIC_|MULTISCOPE_REAL_UPDATE)' "$LOG" | tail -n 26

echo '===== SAMPLED GPU MEMORY PEAKS ====='
"$PY" - "$CSV" <<'PY'
import csv, sys
peaks={}
with open(sys.argv[1],newline='') as f:
    for row in csv.reader(f):
        if len(row)<4:
            continue
        try:
            gpu=int(row[1].strip()); used=int(row[2].strip())
        except ValueError:
            continue
        peaks[gpu]=max(peaks.get(gpu,0),used)
for gpu,mib in sorted(peaks.items()):
    print(f'GPU_{gpu}_SAMPLED_PEAK_MIB={mib}')
    print(f'GPU_{gpu}_SAMPLED_PEAK_GIB={mib/1024:.3f}')
assert set(peaks)=={0,1}
print('GPU_MEMORY_MONITOR=PASS')
PY

echo '===== EVIDENCE TO UPLOAD ====='
echo "REPORT=$REPORT"
echo "GPU_LOG=$LOG"
echo "GPU_MEMORY_CSV=$CSV"
echo 'LONG_TRAINING_STARTED=NO'
echo 'PRODUCTION_CHECKPOINT_SAVED=NO'
echo 'GPU_ONE_STEP_QUALIFICATION=PASS'
