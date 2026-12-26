#!/usr/bin/env python3
"""Standalone clean ForceVLA last-N trainer. No LoRA, pi0 pretrained init.

Uses native OpenPI model, deterministic ForceVLA replay, compact FP32 masters,
BF16 frozen storage/compute, Optax AdamW, atomic checksum-verified checkpoint
transactions, and strict resume. GPU execution must be qualified on target host.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone

NAME = "forcevla_lerobot_language_v2_25d_train"
CONTRACT_NAME = "doosan_forcevla_25d_32d_compat_contract"
PIN = "f56002ffdbfcaca0300b710330ad4c5c3bddd374"
STOP = {"signal": None}


def on_signal(signum, frame):
    del frame
    STOP["signal"] = signum


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fd:
        for part in iter(lambda: fd.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def directory_fingerprint(path: Path) -> tuple[str, int, int]:
    """Hash all pretrained checkpoint bytes, independent of target host location."""
    from forcevla_lastn_checkpoint_v1 import canonical_hash
    path = path.resolve()
    if not path.is_dir():
        raise RuntimeError("Pretrained checkpoint path not found: " + str(path))
    records = []
    for file in sorted(path.rglob("*")):
        if file.is_symlink():
            raise RuntimeError("Symlink in pretrained checkpoint path")
        if file.is_file():
            records.append((file.relative_to(path).as_posix(), file.stat().st_size, file_sha(file)))
    if not records:
        raise RuntimeError("Empty pretrained checkpoint directory")
    return canonical_hash(records), len(records), sum(size for _, size, _ in records)


def source_fingerprint(script_root: Path, worktree: Path) -> str:
    from forcevla_lastn_checkpoint_v1 import canonical_hash
    dependencies = (
        "forcevla_lastn_compact_v1.py", "forcevla_lastn_checkpoint_v1.py",
        "forcevla_lastn_train_v1.py", "last1_compact.py", "last1_multiscope_compact_v2.py",
    )
    frozen_source = (
        "src/openpi/models/gemma.py", "src/openpi/models/siglip.py",
        "src/openpi/models/pi0_force.py", "src/openpi/models/limoe_simple.py",
        "src/openpi/training/config.py", "src/openpi/training/data_loader.py",
        "src/openpi/training/forcevla_reliable_loader.py",
        "src/openpi/training/forcevla_replay.py",
        "src/openpi/training/optimizer.py", "src/openpi/training/sharding.py",
        "src/openpi/training/weight_loaders.py",
    )
    return canonical_hash(
        [("script/" + f, file_sha(script_root / f)) for f in dependencies] +
        [("source/" + f, file_sha(worktree / f)) for f in frozen_source]
    )


def git_pin(worktree: Path):
    if subprocess.check_output(["git", "-C", str(worktree), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise RuntimeError("ForceVLA pinned source commit mismatch")
    if subprocess.check_output(["git", "-C", str(worktree), "branch", "--show-current"], text=True).strip() != "thesis/forcevla-last1-action-v1":
        raise RuntimeError("Wrong ForceVLA worktree branch")
    # The new entrypoints are untracked additions, so require committed files unchanged.
    for args in (("diff", "--quiet"), ("diff", "--cached", "--quiet")):
        if subprocess.call(["git", "-C", str(worktree), *args]):
            raise RuntimeError("Pinned tracked source modified")


def build_config(args):
    from openpi.training import config as training_config, weight_loaders
    cfg = training_config.get_config(CONTRACT_NAME)
    cfg = replace(cfg,
        exp_name="LASTN_CLEAN_PORT_V1", project_name="doosan-forcevla-clean-lastn",
        model=replace(cfg.model, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m"),
        data=replace(cfg.data, repo_id=NAME), assets_base_dir=str(args.assets_base),
        checkpoint_base_dir=str(args.run_root / "unused-openpi-checkpoints"),
        weight_loader=weight_loaders.Pi0GuidanceWeightLoader(str(args.pretrained)),
        num_train_steps=args.max_updates, batch_size=args.batch,
        num_workers=0, fsdp_devices=args.fsdp_devices, ema_decay=None,
        wandb_enabled=False, resume=False, overwrite=False,
        lr_schedule=replace(cfg.lr_schedule, warmup_steps=1000, peak_lr=2.5e-5,
                            decay_steps=36000, decay_lr=2.5e-6),
    )
    if not (cfg.model.state_dim == 25 and cfg.model.proprio_dim == 19 and
            cfg.model.wrench_dim == 6 and cfg.model.action_dim == 32 and
            cfg.model.state_proj_dim == 32 and cfg.model.action_horizon == 50):
        raise RuntimeError("Robot state/action contract drift")
    return cfg


def data_checks(args):
    info = args.data_root / NAME / "meta/info.json"
    stats = args.assets_base / CONTRACT_NAME / NAME / "norm_stats.json"
    if not info.is_file() or not stats.is_file():
        raise RuntimeError(f"Missing train metadata or norm stats: {info} {stats}")
    meta = json.loads(info.read_text())
    if (meta.get("total_episodes"), meta.get("total_frames"), meta.get("splits")) != \
            (255, 289703, {"train": "0:255"}):
        raise RuntimeError("Frozen 255-episode training split changed")
    return info, stats


def contract_stage(args):
    import flax.nnx as nnx
    import jax
    from forcevla_lastn_compact_v1 import selection_contract
    if jax.default_backend() != "cpu":
        raise RuntimeError("Contract stage must run on CPU")
    cfg = build_config(args)
    abstract = jax.eval_shape(lambda: nnx.state(cfg.model.create(jax.random.key(cfg.seed))))
    c = selection_contract(abstract, args.scope, args.last_n)
    expected = (64_125_988 + args.last_n * (17_303_552 +
                (125_344_080 if args.scope == "all3" else 0)))
    if c["trainable_elements"] != expected:
        raise RuntimeError("Unexpected compact trainable count")
    print("FREEZE_CONTRACT=" + json.dumps({k: v for k, v in c.items() if k != "selected"}, sort_keys=True), flush=True)
    print("PRETRAINED_RESTORE_STARTED=NO", flush=True)
    print("GPU_TRAINING_STARTED=NO", flush=True)
    print("LASTN_CPU_CONTRACT=PASS", flush=True)


def checkpoint_test(args):
    """Small CPU-only test: transactional save, tamper rejection, exact resume."""
    import tempfile
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    import optax
    from forcevla_lastn_checkpoint_v1 import save_checkpoint, load_checkpoint
    if jax.default_backend() != "cpu":
        raise RuntimeError("Checkpoint test must run on CPU")
    cfg = build_config(args)
    tx = optax.adamw(1e-3)
    master = {"mock/action": jnp.array([[0.1, 0.2]], dtype=jnp.float32),
              "mock/force": jnp.arange(4, dtype=jnp.float32)}
    opt = tx.init(master)
    updates, next_opt = tx.update(jax.tree.map(jnp.ones_like, master), opt, master)
    new_master = optax.apply_updates(master, updates)
    contract = {"synthetic": True, "scope": args.scope, "last_n": args.last_n}
    with tempfile.TemporaryDirectory(prefix="forcevla-lastn-checkpoint-") as td:
        root = Path(td)
        saved = save_checkpoint(root, 1, new_master, next_opt, contract)
        got_master, got_opt, manifest = load_checkpoint(root, 1, master, opt, contract)
        if set(got_master) != set(new_master):
            raise RuntimeError("Checkpoint master keys drift")
        for k in new_master:
            if not bool(jnp.array_equal(jnp.asarray(got_master[k]), new_master[k])):
                raise RuntimeError("Checkpoint master bytes changed")
        a, _ = jax.tree_util.tree_flatten(next_opt)
        b, _ = jax.tree_util.tree_flatten(got_opt)
        if len(a) != len(b) or not all(bool(jnp.array_equal(x, y)) for x, y in zip(a, b)):
            raise RuntimeError("Checkpoint optimizer bytes changed")
        try:
            load_checkpoint(root, 1, master, opt, {**contract, "last_n": 999})
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Resume unexpectedly accepted wrong contract")
        first = next(saved.glob("train-*.npy"))
        with first.open("r+b") as f:
            f.seek(18)
            byte = f.read(1)
            f.seek(18)
            f.write(bytes([byte[0] ^ 1]))
        try:
            load_checkpoint(root, 1, master, opt, contract)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Resume unexpectedly accepted corrupt checkpoint")
        print("CHECKPOINT_FILES=" + str(len(manifest["files"])), flush=True)
    print("CHECKPOINT_ROUNDTRIP=PASS", flush=True)
    print("CHECKPOINT_TAMPER_REJECTION=PASS", flush=True)
    print("CHECKPOINT_CONTRACT_REJECTION=PASS", flush=True)
    print("REAL_CHECKPOINT_SAVED=NO", flush=True)
    print("LASTN_CHECKPOINT_UNIT_TEST=PASS", flush=True)


def train(args):
    import flax.nnx as nnx
    import flax.traverse_util as traverse_util
    import jax
    import jax.numpy as jnp
    import numpy as np
    from openpi.training import sharding
    from openpi.training.forcevla_replay import ReplayContract
    from openpi.training.forcevla_reliable_loader import create_replay_data_loader
    from openpi.shared import array_typing as at
    from forcevla_lastn_checkpoint_v1 import (available_steps, load_checkpoint, save_checkpoint,
                                                 canonical_hash)
    from forcevla_lastn_compact_v1 import (selection_contract, extract_compact,
                                           freeze_to_bf16, compact_adamw, one_update)
    if not args.enable_training:
        raise RuntimeError("Explicit --enable-training required")
    if jax.process_count() != 1:
        raise RuntimeError("Only one JAX process is supported by deterministic loader")
    if not all(d.platform == "gpu" for d in jax.devices()) or len(jax.devices()) != args.devices:
        raise RuntimeError(f"Expected {args.devices} CUDA devices, got {jax.devices()}")
    if args.batch % args.devices:
        raise RuntimeError("Global batch must be divisible by GPU count")
    cfg = build_config(args)
    info, stats = data_checks(args)
    source_hash = source_fingerprint(Path(__file__).parent, args.worktree)
    base_hash, base_count, base_bytes = directory_fingerprint(args.pretrained)
    print("BASE_WEIGHT_SHA256=" + base_hash, flush=True)
    print("BASE_WEIGHT_BYTES=" + str(base_bytes), flush=True)
    print("BASE_WEIGHT_FILES=" + str(base_count), flush=True)
    mesh = sharding.make_mesh(cfg.fsdp_devices)
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    seed_key = jax.random.key(cfg.seed)
    init_key = jax.random.split(seed_key)[1]
    # Fingerprint is path-independent, except paths used to find the files.
    c = {"schema": "forcevla-lastn-replay-contract-v1", "source_commit": PIN,
         "port_source_sha256": source_hash, "base_sha256": base_hash,
         "dataset_info_sha256": file_sha(info), "norm_stats_sha256": file_sha(stats),
         "scope": args.scope, "last_n": args.last_n, "seed": cfg.seed,
         "batch_size": args.batch, "devices": args.devices, "fsdp_devices": cfg.fsdp_devices,
         "max_updates": args.max_updates, "action_horizon": 50, "semantic_actions": 7,
         "lr_warmup_steps": cfg.lr_schedule.warmup_steps,
         "lr_peak": cfg.lr_schedule.peak_lr, "lr_decay_steps": cfg.lr_schedule.decay_steps,
         "lr_min": cfg.lr_schedule.decay_lr, "optimizer": repr(cfg.optimizer),
         "model": "gemma_2b+gemma_300m, forcevla-limoe, no-lora"}
    run_dir = args.run_root.resolve()
    steps_dir = run_dir / "checkpoints"
    if not args.resume:
        if run_dir.exists():
            raise FileExistsError(f"Run directory exists: {run_dir}; explicitly choose --resume for continuation")
        run_dir.mkdir(parents=True)
        steps_dir.mkdir()
        from forcevla_lastn_checkpoint_v1 import _json_atomic_new
        _json_atomic_new(run_dir / "training_contract.json", c)
    else:
        if not steps_dir.is_dir() or not (run_dir / "training_contract.json").is_file():
            raise RuntimeError("Run directory lacks training contract")
        if json.loads((run_dir / "training_contract.json").read_text()) != c:
            raise RuntimeError("Run fingerprint changed; refusing resume")
    existing = available_steps(steps_dir)
    if args.resume and not existing:
        raise RuntimeError("No complete checkpoint to resume")
    if args.resume and args.resume_step is not None and args.resume_step not in existing:
        raise RuntimeError("Requested resume step is missing")
    if not args.resume and existing:
        raise RuntimeError("Unexpected checkpoint in new run")
    restored_step = (args.resume_step if args.resume_step is not None else max(existing)) if args.resume else 0
    if any(s > restored_step for s in existing):
        raise RuntimeError("A newer checkpoint exists; refusing to branch over history")
    target = min(args.max_updates, restored_step + args.stop_after)
    if target <= restored_step:
        raise RuntimeError("No update interval left")
    replay = ReplayContract(289703, cfg.batch_size, cfg.seed, file_sha(info), file_sha(stats))
    print("REPLAY_DIGEST=" + str(replay.digest), flush=True)
    print("MODEL_SCOPE=" + args.scope + " LAST_N=" + str(args.last_n), flush=True)
    print("RESTORED_COMPLETED_UPDATES=" + str(restored_step), flush=True)
    loader = create_replay_data_loader(cfg, replay, completed_updates=restored_step,
        target_updates=target, info_path=info, norm_stats_path=stats, sharding=data_sharding)
    graphdef, shape_state = jax.eval_shape(lambda key: nnx.split(cfg.model.create(key)), init_key)
    summary = selection_contract(shape_state, args.scope, args.last_n)
    print("COMPACT_TRAINABLE_ELEMENTS=" + str(summary["trainable_elements"]), flush=True)
    shapes = shape_state.to_pure_dict()
    partial = cfg.weight_loader.load(shapes)
    at.check_pytree_equality(expected=shapes, got=partial, check_shapes=True, check_dtypes=True)
    partial = traverse_util.unflatten_dict({k: v for k, v in traverse_util.flatten_dict(partial).items()
                                            if not isinstance(v, jax.ShapeDtypeStruct)})
    if len(traverse_util.flatten_dict(partial)) < 50:
        raise RuntimeError("Original pi0 pretrained weights were not loaded")
    print("PRETRAINED_PI0_RESTORE=PASS", flush=True)
    tx = compact_adamw(cfg.optimizer, cfg.lr_schedule)
    def initialize(key, weights=None):
        model = cfg.model.create(key)
        state = nnx.state(model)
        if weights is not None:
            state.replace_by_pure_dict(weights)
        master = extract_compact(state, args.scope, args.last_n)
        return freeze_to_bf16(state), master, tx.init(master)
    init_shape = jax.eval_shape(initialize, init_key)
    shard = sharding.fsdp_sharding(init_shape, mesh, log=False)
    fn = jax.jit(initialize, in_shardings=(replicated, replicated), out_shardings=shard,
                 donate_argnums=(1,))
    print("INITIALIZATION_AND_SHARDING=STARTED", flush=True)
    frozen, master, opt_state = fn(init_key, partial)
    jax.block_until_ready((frozen, master, opt_state))
    del partial
    print("INITIALIZATION_AND_SHARDING=PASS", flush=True)
    if args.resume:
        loaded_master, loaded_opt, meta = load_checkpoint(steps_dir, restored_step, master, opt_state, c)
        master = jax.tree.map(lambda x, s: jax.device_put(x, s), loaded_master, shard[1])
        opt_state = jax.tree.map(lambda x, s: jax.device_put(x, s), loaded_opt, shard[2])
        jax.block_until_ready((master, opt_state))
        print("CHECKPOINT_RESTORE=PASS STEP=" + str(restored_step), flush=True)
    def run_step(frozen_state, selected, optimizer_state, batch, key):
        new_master, new_optimizer, metrics = one_update(graphdef, frozen_state, selected,
            optimizer_state, tx, key, batch, args.scope, args.last_n)
        return new_master, new_optimizer, metrics
    step_fn = jax.jit(run_step,
        in_shardings=(shard[0], shard[1], shard[2], data_sharding, replicated),
        out_shardings=(shard[1], shard[2], replicated), donate_argnums=(1, 2))
    print("TRAIN_LOOP=STARTED", flush=True)
    step = restored_step
    with sharding.set_mesh(mesh):
        for batch in loader:
            key = jax.random.fold_in(seed_key, step)
            master, opt_state, metrics = step_fn(frozen, master, opt_state, batch, key)
            jax.block_until_ready((master, opt_state, metrics))
            step += 1
            vals = {name: float(np.asarray(jax.device_get(x))) for name, x in metrics.items()}
            if not all(math.isfinite(x) for x in vals.values()):
                raise RuntimeError("Nonfinite loss or gradients at step " + str(step))
            if step == restored_step + 1 or step % args.log_every == 0:
                print("TRAIN_METRIC=" + json.dumps({"step": step, **vals}, sort_keys=True), flush=True)
            due = step % args.checkpoint_every == 0 or step == target or STOP["signal"] is not None
            if due:
                loc = save_checkpoint(steps_dir, step, master, opt_state, c)
                print("CHECKPOINT_COMMITTED_STEP=" + str(step), flush=True)
                print("CHECKPOINT_PATH=" + str(loc), flush=True)
            if STOP["signal"] is not None:
                print("SAFE_STOP_SIGNAL=" + str(STOP["signal"]), flush=True)
                break
            if step >= target:
                break
    if step <= restored_step:
        raise RuntimeError("No optimizer updates completed")
    if step != target and STOP["signal"] is None:
        raise RuntimeError(f"Replay loader exhausted early: {step} != {target}")
    print("COMPLETED_UPDATES=" + str(step), flush=True)
    print("FROZEN_BACKBONE_NOT_IN_OPTIMIZER=PASS", flush=True)
    print("LASTN_TRAINING_SEGMENT=PASS", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("contract", "checkpoint-test", "train"), required=True)
    p.add_argument("--worktree", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--assets-base", type=Path, required=True)
    p.add_argument("--pretrained", type=Path, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--scope", choices=("action", "all3"), required=True)
    p.add_argument("--last-n", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--fsdp-devices", type=int, default=1)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--max-updates", type=int, default=36000)
    p.add_argument("--stop-after", type=int, default=10)
    p.add_argument("--checkpoint-every", type=int, default=5)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-step", type=int, default=None)
    p.add_argument("--enable-training", action="store_true")
    args = p.parse_args()
    args.worktree = args.worktree.resolve()
    args.data_root = args.data_root.resolve()
    args.assets_base = args.assets_base.resolve()
    args.pretrained = args.pretrained.resolve()
    args.run_root = args.run_root.resolve()
    if args.batch < 1 or args.devices < 1 or args.fsdp_devices < 1 or args.devices % args.fsdp_devices:
        raise RuntimeError("Invalid batch/device/FSDP configuration")
    if args.checkpoint_every < 1 or args.stop_after < 1 or args.log_every < 1 or args.max_updates < 1:
        raise RuntimeError("Invalid update/checkpoint limits")
    if args.max_updates < args.stop_after:
        raise RuntimeError("stop-after exceeds maximum updates")
    if args.resume_step is not None and not args.resume:
        raise RuntimeError("--resume-step requires --resume")
    if args.resume and args.stage != "train":
        raise RuntimeError("Resume is meaningful only for training")
    git_pin(args.worktree)
    # Avoid accidental HF calls before LeRobot import; the dataset is local.
    os.environ["HF_LEROBOT_HOME"] = str(args.data_root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    data_checks(args)
    if args.stage == "contract":
        contract_stage(args)
    elif args.stage == "checkpoint-test":
        checkpoint_test(args)
    else:
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(signum, on_signal)
        train(args)

if __name__ == "__main__":
    main()
