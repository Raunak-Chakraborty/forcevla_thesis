"""Strict compact transaction checkpoints for JAX/ForceVLA last-N training.

Uses NumPy .npy files for FP32 trainables and Optax state, avoiding pickles and
version-sensitive Orbax restoration of Optax namedtuples. Restores into the
*existing* typed Optax tree, whose treedef, shapes and dtypes must match.
The original frozen pi0 weights are never copied or saved in a training checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import jax
import numpy as np

SCHEMA = "forcevla-clean-lastn-compact-transaction-v1"
STEP_PATTERN = re.compile(r"^step-([0-9]{6})$")


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(obj) -> str:
    return sha_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def _fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _json_atomic_new(path: Path, content):
    payload = (json.dumps(content, indent=2, sort_keys=True) + "\n").encode()
    with path.open("xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())


def _write_array(path: Path, value, kind: str, key: str) -> dict:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    array = np.asarray(jax.device_get(value))
    if array.dtype.hasobject:
        raise TypeError(f"Object dtype disallowed: {kind} {key}")
    if kind == "trainable" and array.dtype != np.dtype("float32"):
        raise TypeError(f"Trainable master must be FP32: {key} {array.dtype}")
    with path.open("xb") as f:
        np.save(f, array, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    return {"file": path.name, "kind": kind, "key": key,
            "shape": list(array.shape), "dtype": str(array.dtype),
            "bytes": path.stat().st_size, "sha256": file_sha(path)}


def tree_layout(tree):
    pairs, treedef = jax.tree_util.tree_flatten_with_path(tree)
    items = []
    for i, (keypath, leaf) in enumerate(pairs):
        array = np.asarray(jax.device_get(leaf))
        items.append({"index": i, "shape": list(array.shape),
                      "dtype": str(array.dtype), "path": str(jax.tree_util.keystr(keypath))})
    return pairs, treedef, items


def save_checkpoint(root: Path, step: int, selected, opt_state, contract: dict) -> Path:
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir() or root.is_symlink():
        raise RuntimeError("Unsafe checkpoint parent")
    if not (1 <= step <= 999999):
        raise ValueError("Invalid completed update number")
    target = root / f"step-{step:06d}"
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing overwrite: {target}")
    stage = Path(tempfile.mkdtemp(prefix=f".pending-{step:06d}-", dir=root))
    try:
        files = []
        keys = sorted(selected)
        for index, key in enumerate(keys):
            files.append(_write_array(stage / f"train-{index:04d}.npy", selected[key], "trainable", key))
        opt_pairs, opt_treedef, opt_layout = tree_layout(opt_state)
        for index, (_, value) in enumerate(opt_pairs):
            files.append(_write_array(stage / f"optimizer-{index:04d}.npy", value, "optimizer", str(index)))
        manifest = {"schema": SCHEMA, "completed_updates": step, "contract": contract,
                    "contract_sha256": canonical_hash(contract), "files": files,
                    "trainable_keys": keys, "optimizer_layout": opt_layout,
                    "optimizer_treedef": str(opt_treedef)}
        _json_atomic_new(stage / "manifest.json", manifest)
        _json_atomic_new(stage / "MANIFEST.sha256.json",
                         {"manifest_sha256": file_sha(stage / "manifest.json")})
        _fsync_dir(stage)
        # No partial final checkpoints: atomic rename only after all bytes and receipts are durable.
        os.rename(stage, target)
        _fsync_dir(root)
        return target
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def available_steps(root: Path) -> list[int]:
    root = Path(root)
    if not root.exists():
        return []
    found = []
    for path in root.iterdir():
        m = STEP_PATTERN.fullmatch(path.name)
        if m and path.is_dir() and not path.is_symlink():
            found.append(int(m.group(1)))
    return sorted(found)


def load_checkpoint(root: Path, step: int, selected_template, optimizer_template,
                    expected_contract: dict):
    root = Path(root).resolve()
    target = root / f"step-{step:06d}"
    if not target.is_dir() or target.is_symlink() or target.resolve().parent != root:
        raise RuntimeError("Invalid checkpoint location")
    if (target / "manifest.json").is_symlink():
        raise RuntimeError("Symlink manifest disallowed")
    manifest = json.loads((target / "manifest.json").read_text())
    sidecar = json.loads((target / "MANIFEST.sha256.json").read_text())
    if file_sha(target / "manifest.json") != sidecar.get("manifest_sha256"):
        raise RuntimeError("Checkpoint manifest SHA mismatch")
    if manifest.get("schema") != SCHEMA or manifest.get("completed_updates") != step:
        raise RuntimeError("Checkpoint format/step mismatch")
    if manifest.get("contract") != expected_contract or manifest.get("contract_sha256") != canonical_hash(expected_contract):
        raise RuntimeError("Training data/config/source/pretrained fingerprint mismatch")
    keys = sorted(selected_template)
    if keys != manifest.get("trainable_keys"):
        raise RuntimeError("Trainable key drift")
    opt_pairs, opt_treedef, opt_layout = tree_layout(optimizer_template)
    if manifest.get("optimizer_layout") != opt_layout or manifest.get("optimizer_treedef") != str(opt_treedef):
        raise RuntimeError("Optimizer tree contract drift")
    files = manifest["files"]
    expected_files = {"manifest.json", "MANIFEST.sha256.json"} | {e["file"] for e in files}
    found_files = {p.name for p in target.iterdir()}
    if found_files != expected_files:
        raise RuntimeError("Unexpected/missing checkpoint files")
    arrays = {}
    for e in files:
        name = e["file"]
        if not re.fullmatch(r"(train|optimizer)-\d{4}\.npy", name):
            raise RuntimeError("Illegal checkpoint file name")
        path = target / name
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("Missing/unsafe checkpoint file")
        if path.stat().st_size != e["bytes"] or file_sha(path) != e["sha256"]:
            raise RuntimeError("Checkpoint array checksum mismatch: " + name)
        arr = np.load(path, allow_pickle=False)
        if list(arr.shape) != e["shape"] or str(arr.dtype) != e["dtype"]:
            raise RuntimeError("Checkpoint array schema mismatch: " + name)
        arrays[name] = arr
    selected = {}
    for i, key in enumerate(keys):
        target_value = selected_template[key]
        arr = arrays[f"train-{i:04d}.npy"]
        if arr.shape != target_value.shape or arr.dtype != np.dtype("float32"):
            raise RuntimeError("FP32 master mismatch: " + key)
        # Materialization/sharding is handled by the caller's jax.device_put.
        selected[key] = arr
    opt_leaves = []
    for i, (_, template) in enumerate(opt_pairs):
        arr = arrays[f"optimizer-{i:04d}.npy"]
        if arr.shape != np.shape(template) or arr.dtype != np.asarray(jax.device_get(template)).dtype:
            raise RuntimeError("Optimizer state shape/dtype mismatch")
        opt_leaves.append(arr)
    optimizer = jax.tree_util.tree_unflatten(opt_treedef, opt_leaves)
    return selected, optimizer, manifest
