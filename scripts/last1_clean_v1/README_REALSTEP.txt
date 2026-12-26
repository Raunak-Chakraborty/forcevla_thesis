ForceVLA Clean Last-1 REAL STEP Qualification v1

Purpose: one update using a REAL held-out-from-validation TRAINING batch, the
local original pi0_base pretrained weights, randomly initialized ForceVLA-specific
force modules, 0 LoRA tensors, and compact AdamW trainables.

Preconditions: 2 RTX A5000 GPUs, pinned thesis/forcevla-last1-action-v1
worktree, pre-existing last1_compact.py, read-only pretrained pi0_base, valid
training dataset/normalization, CPU contract preflight passes.

PROCEDURE
1. Run --stage contract with JAX_PLATFORMS=cpu; checks abstract trainability.
2. Only if it passes, run --stage gpu with exactly 2 visible GPUs and batch 2.
   GPU stage performs exactly ONE optimizer update; no production checkpoint.

Precautions:
- This source has not been runtime-tested in user's JAX 0.5.3 / Flax
  environment. Fail closed and provide the detailed log if incompatible.
- Full model startup/tracing can use substantial VRAM and take time.
- Pilot does not verify checkpoint save/restore/resume; those come next.
- Pilot does not establish any eventual performance or real-robot readiness.
- Existing LoRA checkpoints, datasets and original pi0_base are not written.
- Compact master weights and FP32 Adam are kept only in device RAM during pilot.
