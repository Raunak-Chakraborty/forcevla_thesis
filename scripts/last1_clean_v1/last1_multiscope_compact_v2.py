"""Compact last-layer-only ForceVLA optimizer selection for action or 3-branch scopes.

Extends an already qualified last-action optimizer without modifying OpenPI's
scanned transformer representation or pretrained checkpoint schema.

Scopes:
  action: final action-expert block (17) + entire force pathway and projections.
  all3:  final action (17), language (17), vision (26) blocks + same full force/projections.

No LoRA weights. Adam state is allocated only for unstacked FP32 masters.
This module does NOT implement a production training loop or checkpointing.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax

from last1_compact import (ACTION_LAST_PATHS, TRAINABLE_PREFIXES, ACTION_DEPTH,
                           freeze_to_bf16, compact_adamw)

VISION_PREFIX = "PaliGemma/img/Transformer/encoderblock/"
LANGUAGE_LAST_PATHS = frozenset({
    "PaliGemma/llm/layers/attn/attn_vec_einsum/w",
    "PaliGemma/llm/layers/attn/kv_einsum/w",
    "PaliGemma/llm/layers/attn/q_einsum/w",
    "PaliGemma/llm/layers/mlp/gating_einsum",
    "PaliGemma/llm/layers/mlp/linear",
    "PaliGemma/llm/layers/pre_attention_norm/scale",
    "PaliGemma/llm/layers/pre_ffw_norm/scale",
})
VISION_DEPTH = 27
EXPECTED_BY_SCOPE = {"action": 81_429_540, "all3": 206_773_620}
EXPECTED_GROUPS_ALL3 = {
    "action": 17_303_552,
    "language": 110_104_576,
    "vision": 15_239_504,
    "force_projection": 64_125_988,
}


def pathstr(path: Any) -> str:
    return "/".join(map(str, path))


def group(name: str, scope: str) -> str | None:
    assert scope in EXPECTED_BY_SCOPE, scope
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


def selection_contract(state: nnx.State, scope: str) -> dict:
    assert scope in EXPECTED_BY_SCOPE
    selected = {}
    counts = dict.fromkeys(EXPECTED_GROUPS_ALL3, 0)
    paths = {key: set() for key in counts}
    for path, var in state.filter(nnx.Param).flat_state().items():
        name = pathstr(path)
        assert "lora" not in name.lower(), name
        g = group(name, scope)
        if g is None:
            continue
        shape = tuple(map(int, var.value.shape))
        if g in ("action", "language", "vision"):
            depth = VISION_DEPTH if g == "vision" else ACTION_DEPTH
            assert len(shape) >= 2 and shape[0] == depth, (name, shape)
            compact_shape = shape[1:]
        else:
            compact_shape = shape
        n = math.prod(compact_shape)
        counts[g] += n
        paths[g].add(name)
        selected[name] = {"group": g, "shape": shape, "compact_shape": compact_shape, "elements": n}
    assert paths["action"] == set(ACTION_LAST_PATHS), sorted(paths["action"])
    assert paths["force_projection"] and any(x.startswith("limoe/") for x in paths["force_projection"])
    assert any(x.startswith("force_in_proj/") for x in paths["force_projection"])
    assert any(x.startswith("action_out_proj/") for x in paths["force_projection"])
    assert counts["action"] == EXPECTED_GROUPS_ALL3["action"], counts
    assert counts["force_projection"] == EXPECTED_GROUPS_ALL3["force_projection"], counts
    if scope == "all3":
        assert paths["language"] == set(LANGUAGE_LAST_PATHS), sorted(paths["language"])
        assert len(paths["vision"]) == 16, (len(paths["vision"]), sorted(paths["vision"]))
        assert counts["language"] == EXPECTED_GROUPS_ALL3["language"], counts
        assert counts["vision"] == EXPECTED_GROUPS_ALL3["vision"], counts
    else:
        assert counts["language"] == counts["vision"] == 0, counts
    assert sum(counts.values()) == EXPECTED_BY_SCOPE[scope], counts
    return {"scope": scope, "counts": counts, "selected": selected, "num_tensors": len(selected),
            "trainable_elements": sum(counts.values())}


def extract_compact(state: nnx.State, scope: str) -> dict[str, jax.Array]:
    out = {}
    for path, var in state.filter(nnx.Param).flat_state().items():
        name = pathstr(path)
        g = group(name, scope)
        if g in ("action", "language", "vision"):
            out[name] = jnp.asarray(var.value[-1], dtype=jnp.float32)
        elif g == "force_projection":
            out[name] = jnp.asarray(var.value, dtype=jnp.float32)
    # Count ensures all parts were selected as intended.
    assert sum(math.prod(v.shape) for v in out.values()) == EXPECTED_BY_SCOPE[scope]
    return out


def overlay_compact(frozen: nnx.State, compact: Mapping[str, jax.Array], scope: str) -> nnx.State:
    assert scope in EXPECTED_BY_SCOPE
    def replace(path, var):
        name = pathstr(path)
        if name not in compact:
            return var
        g = group(name, scope)
        assert g is not None
        value = compact[name]
        if g in ("action", "language", "vision"):
            depth = VISION_DEPTH if g == "vision" else ACTION_DEPTH
            assert var.value.shape[0] == depth and var.value.shape[1:] == value.shape, name
            # Frozen prefix is explicitly stop-gradient and is never an optimizer leaf.
            new_value = jnp.concatenate(
                [jax.lax.stop_gradient(var.value[:-1]), value[None].astype(var.value.dtype)], axis=0)
        else:
            assert var.value.shape == value.shape, name
            new_value = value.astype(var.value.dtype)
        return var.replace(value=new_value)
    return frozen.map(replace)


def compute_loss_and_grads(*, model_def, frozen_state: nnx.State,
                           compact_params: Mapping[str, jax.Array], rng: jax.Array,
                           batch, scope: str):
    obs, actions, validity = batch
    def loss_fn(trainable):
        model = nnx.merge(model_def, overlay_compact(frozen_state, trainable, scope))
        model.train()
        loss_steps = model.compute_loss(rng, obs, actions, train=True)
        assert validity.shape == loss_steps.shape, (validity.shape, loss_steps.shape)
        weights = validity.astype(loss_steps.dtype)
        return jnp.sum(loss_steps * weights) / jnp.maximum(jnp.sum(weights), 1.0)
    return jax.value_and_grad(loss_fn)(compact_params)


def one_update(*, model_def, frozen_state: nnx.State,
               compact_params: Mapping[str, jax.Array], opt_state,
               tx: optax.GradientTransformation, rng: jax.Array, batch, scope: str):
    loss, gradients = compute_loss_and_grads(model_def=model_def, frozen_state=frozen_state,
        compact_params=compact_params, rng=rng, batch=batch, scope=scope)
    updates, new_opt = tx.update(gradients, opt_state, compact_params)
    updated = optax.apply_updates(compact_params, updates)
    return updated, new_opt, {"loss": loss, "grad_norm": optax.global_norm(gradients),
             "valid_action_fraction": jnp.mean(batch[2].astype(jnp.float32))}
