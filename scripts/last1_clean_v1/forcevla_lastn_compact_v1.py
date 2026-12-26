"""ForceVLA (Flax NNX): compact FP32 last-N full-weight fine-tuning.

Ported XR-1 philosophy (exact layer selection, frozen backbone, FP32
trainable master weights, compact AdamW) to NNX's scanned parameter arrays.
No PyTorch-specific code, no LoRA, no checkpoint side effects.

Scope 'action': final N action expert blocks + complete Force-MoE and projections.
Scope 'all3': final N action, Gemma language and SigLIP vision blocks + same.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax

from last1_compact import ACTION_LAST_PATHS, TRAINABLE_PREFIXES, ACTION_DEPTH, freeze_to_bf16
from last1_multiscope_compact_v2 import LANGUAGE_LAST_PATHS, VISION_PREFIX, VISION_DEPTH

BASE_GROUP_ELEMENTS = {"action": 17_303_552, "language": 110_104_576,
                       "vision": 15_239_504, "force_projection": 64_125_988}


def pathstr(path: Any) -> str:
    return "/".join(map(str, path))


def classification(name: str, scope: str) -> str | None:
    if scope not in ("action", "all3"):
        raise ValueError(f"Unknown scope: {scope}")
    if name in ACTION_LAST_PATHS:
        return "action"
    if name.startswith(TRAINABLE_PREFIXES):
        return "force_projection"
    if scope == "all3":
        if name in LANGUAGE_LAST_PATHS:
            return "language"
        if name.startswith(VISION_PREFIX):
            return "vision"
    return None


def expected_counts(scope: str, last_n: int) -> dict[str, int]:
    if last_n not in (1, 2, 3):
        raise ValueError("last_n must be 1, 2 or 3")
    if scope not in ("action", "all3"):
        raise ValueError(f"Unknown scope: {scope}")
    return {name: (size if name == "force_projection" else
                   last_n * size if (scope == "all3" or name == "action") else 0)
            for name, size in BASE_GROUP_ELEMENTS.items()}


def selection_contract(state: nnx.State, scope: str, last_n: int) -> dict:
    expected = expected_counts(scope, last_n)
    counts = dict.fromkeys(BASE_GROUP_ELEMENTS, 0)
    selected = {}
    for path, var in state.filter(nnx.Param).flat_state().items():
        name = pathstr(path)
        if "lora" in name.lower():
            raise RuntimeError(f"LoRA parameter unexpectedly present: {name}")
        kind = classification(name, scope)
        if kind is None:
            continue
        shape = tuple(map(int, var.value.shape))
        if kind in ("action", "language", "vision"):
            depth = VISION_DEPTH if kind == "vision" else ACTION_DEPTH
            if len(shape) < 2 or shape[0] != depth:
                raise RuntimeError(f"Unexpected scanned shape: {name} {shape}")
            compact_shape = (last_n, *shape[1:])
        else:
            compact_shape = shape
        elements = math.prod(compact_shape)
        selected[name] = {"group": kind, "full_shape": shape,
                          "shape": compact_shape, "elements": elements}
        counts[kind] += elements
    if counts != expected:
        raise RuntimeError(f"Trainability contract mismatch: observed={counts} expected={expected}")
    paths = {k: {name for name, entry in selected.items() if entry["group"] == k}
             for k in counts}
    if paths["action"] != set(ACTION_LAST_PATHS):
        raise RuntimeError("Action path drift")
    if scope == "all3":
        if paths["language"] != set(LANGUAGE_LAST_PATHS) or len(paths["vision"]) != 16:
            raise RuntimeError("Vision/language path drift")
    force_paths = paths["force_projection"]
    for prefix in ("limoe/", "force_in_proj/", "action_out_proj/", "state_proj/"):
        if not any(name.startswith(prefix) for name in force_paths):
            raise RuntimeError("Missing force/projection path: " + prefix)
    return {"scope": scope, "last_n": last_n, "counts": counts,
            "selected": selected, "trainable_elements": sum(counts.values()),
            "trainable_tensor_count": len(selected), "lora_tensors": 0}


def extract_compact(state: nnx.State, scope: str, last_n: int) -> dict[str, jax.Array]:
    contract = selection_contract(state, scope, last_n)
    arrays = {}
    for path, var in state.filter(nnx.Param).flat_state().items():
        name = pathstr(path)
        kind = classification(name, scope)
        if kind in ("action", "language", "vision"):
            arrays[name] = jnp.asarray(var.value[-last_n:], dtype=jnp.float32)
        elif kind == "force_projection":
            arrays[name] = jnp.asarray(var.value, dtype=jnp.float32)
    if set(arrays) != set(contract["selected"]):
        raise RuntimeError("Extracted compact keys do not match contract")
    return arrays


def overlay_compact(frozen_state: nnx.State, selected: Mapping[str, jax.Array],
                    scope: str, last_n: int) -> nnx.State:
    expected = expected_counts(scope, last_n)
    assert sum(math.prod(a.shape) for a in selected.values()) == sum(expected.values())
    def replace(path, var):
        name = pathstr(path)
        if name not in selected:
            return var
        kind = classification(name, scope)
        trainable = selected[name]
        if kind in ("action", "language", "vision"):
            depth = VISION_DEPTH if kind == "vision" else ACTION_DEPTH
            if var.value.shape[0] != depth or var.value.shape[1:] != trainable.shape[1:] or trainable.shape[0] != last_n:
                raise ValueError(f"Incompatible compact tensor {name}")
            newval = jnp.concatenate((jax.lax.stop_gradient(var.value[:-last_n]),
                                       trainable.astype(var.value.dtype)), axis=0)
        elif kind == "force_projection":
            if var.value.shape != trainable.shape:
                raise ValueError(f"Incompatible projection shape {name}")
            newval = trainable.astype(var.value.dtype)
        else:
            raise RuntimeError(f"Unexpected selected parameter {name}")
        return var.replace(value=newval)
    return frozen_state.map(replace)


def compact_adamw(optimizer_config, lr_schedule) -> optax.GradientTransformation:
    from openpi.training.optimizer import create_optimizer
    return create_optimizer(optimizer_config, lr_schedule, weight_decay_mask=None)


def loss_and_grads(graphdef, frozen, selected, rng, batch, scope, last_n):
    obs, actions, validity = batch
    def loss_fn(master):
        model = nnx.merge(graphdef, overlay_compact(frozen, master, scope, last_n))
        model.train()
        loss_steps = model.compute_loss(rng, obs, actions, train=True)
        if validity.shape != loss_steps.shape:
            raise ValueError(f"Invalid validity mask {validity.shape} != {loss_steps.shape}")
        mask = validity.astype(loss_steps.dtype)
        return jnp.sum(loss_steps * mask) / jnp.maximum(jnp.sum(mask), 1.0)
    return jax.value_and_grad(loss_fn)(selected)


def one_update(graphdef, frozen, selected, opt_state, optimizer, rng, batch, scope, last_n):
    loss, grads = loss_and_grads(graphdef, frozen, selected, rng, batch, scope, last_n)
    updates, new_state = optimizer.update(grads, opt_state, selected)
    new_selected = optax.apply_updates(selected, updates)
    metrics = {"loss": loss, "grad_norm": optax.global_norm(grads),
               "valid_action_fraction": jnp.mean(batch[2].astype(jnp.float32))}
    return new_selected, new_state, metrics
