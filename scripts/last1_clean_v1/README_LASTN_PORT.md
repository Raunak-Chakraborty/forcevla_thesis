# ForceVLA clean last-N: XR-1 philosophy port (v1)

**Upstream XR-1 reference:** [`Raunak-Chakraborty/xr1_thesis`](https://github.com/Raunak-Chakraborty/xr1_thesis), branch `thesis/xr1-sync500-last2-combined-v1`, SHA `eeda3614db79c45f5e38e898e5c68c7da10d8db7`. Reviewed source: `xr1/mibot/utils/doosan_last_n.py`, `doosan_compact_fp32.py`, `doosan_replay.py`, `claix_checkpoint.py`, `xr1/tools/train_doosan_compact.py`, and Sync-500/last-2 testing and job scripts.

**ForceVLA source pinned:** `f56002ffdbfcaca0300b710330ad4c5c3bddd374`; worktree `thesis/forcevla-last1-action-v1`. The changes live only in `scripts/last1_clean_v1/`; existing LoRA and 36k checkpoints are untouched.

## Ported behavior

- `--scope action` trains the final N of **18** Gemma action-expert blocks; `--scope all3` additionally trains final N of 18 language and final N of 27 SigLIP vision blocks.
- `--last-n` 1, 2 or 3. Exactly N contiguous slices at the end of each stacked `nn.scan` tensor are FP32 trainable masters. All previous slices remain frozen BF16 model storage.
- The entire force-MoE (`limoe`), force input projection, action/state projections and time MLPs remain trainable, independently of N.
- No LoRA adapters. Pretrained initialization uses the original `pi0_base` and initializes force-only modules using a pinned PRNG seed.
- Compact optimizer state is allocated only for selected FP32 weights and the complete force path. BF16 compute, existing Optax schedule, masked 7D over 50-step horizon, deterministic LeRobot replay.
- Compact checkpoints consist of selected master tensors and Optax state, with exact filenames, shapes/dtypes, SHA256 per array, a cryptographic manifest receipt and atomic publication. Frozen π0 weights remain external.
- Strict resume checks scope/N, source digest, original π0 bytes, dataset metadata/norm hashes, seed, batch, GPU topology, LR schedule, optimizer and update target. Cursor is completed optimizer steps (never worker prefetch).
- SIGUSR1/TERM/INT requests a safe checkpoint after the current optimizer step (no unsafe interrupt during serialization).

## Workstation CPU preflight

Install all three `.py` files in `scripts/last1_clean_v1` of the isolated ForceVLA worktree. `PYTHONPATH` must include that directory and the pinned OpenPI/LeRobot/dlimp sources. Run:

```
python forcevla_lastn_train_v1.py --stage contract --scope all3 --last-n 1 \
 --worktree "$WT" --data-root "$DATA" --assets-base "$ASSETS" \
 --pretrained "$PI0" --run-root "$OUT/unused" --devices 2 --fsdp-devices 2 --batch 2
python forcevla_lastn_train_v1.py --stage checkpoint-test --scope all3 --last-n 1 \
 --worktree "$WT" --data-root "$DATA" --assets-base "$ASSETS" \
 --pretrained "$PI0" --run-root "$OUT/unused" --devices 2 --fsdp-devices 2 --batch 2
```

Repeat shape contract for n=2 and n=3 in all3 and action scopes. CPU contract deliberately does not allocate 3.3B pretrained weights.

## CLAIX H100

Use `run_lastn_h100_qualification_TEMPLATE.sh` **only after** staging the ForceVLA source, pretrained π0, LeRobot dataset, norm assets and compatible JAX environment on the allocated H100 node. Supply required `FV_*` environment paths; the script does not submit a Slurm job itself. The H100 short run has **not** been tested by this artifact. `--fsdp-devices 1` for one GPU; do not reuse the 2×A5000 topology.

Do **not** launch 36k production steps until: (1) CPU contracts/checkpoint unit test pass; (2) all3 5-step GPU trial on H100 succeeds with finite loss; (3) restore/resume from step 5 succeeds to 10; (4) frozen parameter integrity and optimizer state are verified; (5) at least one held-out observation gives valid predictions; and (6) GPU peak, runtime and source SHA are recorded.

## Model/experiment limitations

This is a **source-complete, unqualified** new trainer, not proof of a working CLAIX production run. The original one-step all3 test on 2×A5000 exhausted memory, so do not attempt it unchanged. Checkpoint serialization, paths, and dtype contracts need testing in the pinned workstation/CLAIX JAX environment. It does not migrate XR-1's Lightning checkpoint bytes into JAX. It intentionally does not include speculative robot deployment or force control logic.
