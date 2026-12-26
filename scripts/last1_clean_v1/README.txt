ForceVLA clean last-1 multi-scope qualification v2

Goal: compare actual one-step GPU memory for either:
  action: final action expert layer 17 + full force MoE and projections (81,429,540 weights)
  all3: final vision 26, language 17, action 17 + full force MoE and projections (206,773,620 weights)

Uses existing OpenPI/ForceVLA code and existing last1_compact.py. No LoRA.
Does not modify the original clean one-step driver, model source, checkpoints or dataset.
No long runs or checkpoint saving. All3 GPU validation is limited to batch 2.

1. Install files in scripts/last1_clean_v1/ without overwriting existing files.
2. Run CPU --stage contract --scope action and --scope all3.
3. Run GPU --stage gpu --scope all3 --batch 2 ONLY after CPU pass.
4. If desired, test --stage gpu --scope action --batch 4 (then 8) as a separate test.

IMPORTANT: a single optimizer update is not stability or resume qualification.
If OOM or numerical failure, stop and attach training log and GPU memory CSV.

Known dataset: 255 episodes / 289,703 frames, action 50x32, supervised 7D,
HF_LEROBOT_HOME=/mnt/robotics_ssd/ktt_rc_robotics_thesis/dataset

Source contract pinned f56002ffdbfcaca0300b710330ad4c5c3bddd374.
After new implementation is committed, update common_contract provenance as appropriate.
