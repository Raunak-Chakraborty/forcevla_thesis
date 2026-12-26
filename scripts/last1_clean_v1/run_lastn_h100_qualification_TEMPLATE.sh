#!/usr/bin/env bash
# TEMPLATE ONLY: use on an allocated CLAIX H100 compute node after staging
# the exact pretrained pi0 weights, ForceVLA dataset, assets and environment.
set -Eeuo pipefail
trap 'rc=$?; echo "EXIT_CODE=$rc"; printf "%0.s#" {1..100}; echo' EXIT

: "${FV_PYTHON:?Set the existing CLAIX JAX Python executable}"
: "${FV_WORKTREE:?Set the ForceVLA worktree path on CLAIX}"
: "${FV_DATA_ROOT:?Set the local train dataset parent path}"
: "${FV_ASSETS_BASE:?Set the root containing the norm_stats assets}"
: "${FV_PI0_PRETRAINED:?Set the original pi0_base/params directory}"
: "${FV_RUN_ROOT:?Set a NEW output directory for the qualification run}"

SCRIPT="$FV_WORKTREE/scripts/last1_clean_v1/forcevla_lastn_train_v1.py"
DEST="$FV_WORKTREE/scripts/last1_clean_v1"
test -x "$FV_PYTHON"
test -f "$SCRIPT"
test -f "$DEST/forcevla_lastn_compact_v1.py"
test -f "$DEST/forcevla_lastn_checkpoint_v1.py"
test -d "$FV_PI0_PRETRAINED"
test -f "$FV_DATA_ROOT/forcevla_lerobot_language_v2_25d_train/meta/info.json"
test ! -e "$FV_RUN_ROOT" # Never overwrite or accidentally resume a prior run.

export PYTHONPATH="$DEST:$FV_WORKTREE/src:${FV_LEROBOT_SRC:?Set LeRobot source root}:${FV_DLIMP_SRC:?Set dlimp source root}"
export HF_LEROBOT_HOME="$FV_DATA_ROOT"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=name --format=csv,noheader)
[[ "${#GPU_IDS[@]}" -eq 1 && "${GPU_IDS[0]}" == *H100* ]]
echo '===== FORCEVLA CLEAN ALL3 LAST-N H100 QUALIFICATION ====='
echo 'SOURCE=original_pi0_PLUS_random_initialized_force_moe'
echo 'LORA=NONE'
echo 'SCOPE=all3 LAST_N=1 UPDATES=5 BATCH=2'

env -u JAX_PLATFORMS -u JAX_PLATFORM_NAME CUDA_VISIBLE_DEVICES=0 \
 "$FV_PYTHON" -u "$SCRIPT" --stage train --enable-training \
 --worktree "$FV_WORKTREE" --data-root "$FV_DATA_ROOT" \
 --assets-base "$FV_ASSETS_BASE" --pretrained "$FV_PI0_PRETRAINED" \
 --run-root "$FV_RUN_ROOT" --scope all3 --last-n 1 \
 --devices 1 --fsdp-devices 1 --batch 2 --max-updates 36000 \
 --stop-after 5 --checkpoint-every 5 --log-every 1

echo 'H100_SHORT_TRAINING_AND_CHECKPOINT=PASS'
