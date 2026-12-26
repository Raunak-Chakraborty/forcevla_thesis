"""ForceVLA last-1 action expert + full force path: compact trainables.

Works with existing OpenPI/JAX Flax NNX model graph. The pretrained model and
its scanned Gemma implementation are not changed. No LoRA tensors are used.
The seven last-layer action-expert arrays are stored as *unstacked* FP32
trainable leaves; all other scanned slices remain in frozen BF16 model state.

This module deliberately contains NO experiment driver, IO, or checkpoint
selection. Those are separate audited steps before any GPU training.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax

# Exact paths confirmed in the clean π0/ForceVLA pretrained-shape audit.
ACTION_LAST_PATHS = frozenset({
    "PaliGemma/llm/layers/attn/attn_vec_einsum_1/w",
    "PaliGemma/llm/layers/attn/kv_einsum_1/w",
    "PaliGemma/llm/layers/attn/q_einsum_1/w",
    "PaliGemma/llm/layers/mlp_1/gating_einsum",
    "PaliGemma/llm/layers/mlp_1/linear",
    "PaliGemma/llm/layers/pre_attention_norm_1/scale",
    "PaliGemma/llm/layers/pre_ffw_norm_1/scale",
})

# Full Force-MoE + force_in_proj and all state/action projections.
TRAINABLE_PREFIXES = (
    "limoe/",
    "force_in_proj/",
    "state_proj/",
    "action_in_proj/",
    "action_out_proj/",
    "action_time_mlp_in/",
    "action_time_mlp_out/",
)

EXPECTED_ELEMENTS = 81_429_540
EXPECTED_ACTION_ELEMENTS = 17_303_552
EXPECTED_OTHER_ELEMENTS = 64_125_988
ACTION_DEPTH = 18


def pathstr(path: Any) -> str:
    return "/".join(map(str, path))


def is_other_trainable(name: str) -> bool:
    return name.startswith(TRAINABLE_PREFIXES)


def _selection(name: str) -> str | None:
    if name in ACTION_LAST_PATHS:
        return "last_action"
    if is_other_trainable(name):
        return "full"
    return None


def summarize_abstract_state(params: nnx.State) -> dict:
    """Shape-only selection contract. No optimizer, data loader or GPU needed."""
    all_params = params.filter(nnx.Param).flat_state()
    selected = {}
    counts = {"last_action": 0, "force_and_projections": 0}
    for path, var in all_params.items():
        name = pathstr(path)
        assert "lora" not in name.lower(), f"LoRA unexpectedly present: {name}"
        selection = _selection(name)
        if selection is None:
            continue
        shape = tuple(int(n) for n in var.value.shape)
        if selection == "last_action":
            assert len(shape) >= 2 and shape[0] == ACTION_DEPTH, (name, shape)
            num = math.prod(shape[1:])
            counts["last_action"] += num
            compact_shape = shape[1:]
        else:
            num = math.prod(shape)
            counts["force_and_projections"] += num
            compact_shape = shape
        selected[name] = {"original_shape": shape, "compact_shape": compact_shape, "elements": num, "mode": selection}
    assert set(ACTION_LAST_PATHS).issubset(selected), sorted(ACTION_LAST_PATHS - set(selected))
    assert counts["last_action"] == EXPECTED_ACTION_ELEMENTS, counts
    assert counts["force_and_projections"] == EXPECTED_OTHER_ELEMENTS, counts
    assert sum(counts.values()) == EXPECTED_ELEMENTS, counts
    assert any(k.startswith("limoe/") for k in selected)
    assert any(k.startswith("force_in_proj/") for k in selected)
    return {"trainable_elements": sum(counts.values()), "action_last_elements": counts["last_action"],
            "force_and_projection_elements": counts["force_and_projections"], "selected": selected,
            "excluded_lora_tensors": 0, "action_depth": ACTION_DEPTH}


def extract_compact(params: nnx.State, *, strict: bool = True) -> dict[str, jax.Array]:
    """Extract FP32 master arrays for only selected trainable parameter values."""
    selected = {}
    for path, var in params.filter(nnx.Param).flat_state().items():
        name = pathstr(path)
        kind = _selection(name)
        if kind == "last_action":
            assert var.value.shape[0] == ACTION_DEPTH, name
            selected[name] = jnp.asarray(var.value[-1], dtype=jnp.float32)
        elif kind == "full":
            selected[name] = jnp.asarray(var.value, dtype=jnp.float32)
    if strict:
        assert set(ACTION_LAST_PATHS).issubset(selected)
        elems = sum(math.prod(v.shape) for v in selected.values())
        assert elems == EXPECTED_ELEMENTS, elems
    return selected


def freeze_to_bf16(state: nnx.State) -> nnx.State:
    """Frozen model storage; trainable FP32 masters live outside this state."""
    # NNX State leaves are VariableState in Flax 0.10.x, not nnx.Param
    # instances. Reuse OpenPI's own typed state_map helper to avoid
    # accidentally leaving pretrained tensors in FP32.
    from openpi.shared import nnx_utils
    return nnx_utils.state_map(state, nnx.Param,
                               lambda var: var.replace(value=var.value.astype(jnp.bfloat16)))


def overlay_compact(frozen: nnx.State, compact: Mapping[str, jax.Array]) -> nnx.State:
    """Reconstruct differentiable full inference state from compact arrays."""
    def replace(path, var):
        name = pathstr(path)
        if name not in compact:
            return var
        array = compact[name]
        if name in ACTION_LAST_PATHS:
            assert var.value.shape[0] == ACTION_DEPTH, name
            assert array.shape == var.value.shape[1:], name
            new_value = jnp.concatenate(
                [jax.lax.stop_gradient(var.value[:-1]), array[None].astype(var.value.dtype)], axis=0)
        else:
            assert var.value.shape == array.shape, name
            new_value = array.astype(var.value.dtype)
        return var.replace(value=new_value)
    return frozen.map(replace)


def compact_adamw(config_optimizer, lr_schedule) -> optax.GradientTransformation:
    """Reuse OpenPI's optimizer factory; optimizer state is compact, not 18x."""
    from openpi.training.optimizer import create_optimizer
    return create_optimizer(config_optimizer, lr_schedule, weight_decay_mask=None)


def compute_loss_and_grads(
    *,
    model_def,
    frozen_state: nnx.State,
    compact_params: Mapping[str, jax.Array],
    rng: jax.Array,
    batch,
):
    """Directly differentiate through the compact FP32 parameters only.

    No NNX DiffState over whole stacked tensors is used. Every other parameter
    is a constant input to autodiff. Shape matches the 36k semantic masked loss.
    """
    obs, actions, validity = batch

    def loss_fn(selected):
        model = nnx.merge(model_def, overlay_compact(frozen_state, selected))
        model.train()
        loss_steps = model.compute_loss(rng, obs, actions, train=True)
        if validity.shape != loss_steps.shape:
            raise ValueError((validity.shape, loss_steps.shape))
        weights = validity.astype(loss_steps.dtype)
        loss = jnp.sum(loss_steps * weights) / jnp.maximum(jnp.sum(weights), 1.0)
        return loss

    return jax.value_and_grad(loss_fn)(compact_params)


def one_update(
    *, model_def, frozen_state: nnx.State, compact_params: Mapping[str, jax.Array],
    opt_state, tx: optax.GradientTransformation, rng: jax.Array, batch,
):
    loss, gradients = compute_loss_and_grads(
        model_def=model_def, frozen_state=frozen_state, compact_params=compact_params,
        rng=rng, batch=batch)
    updates, opt_state_new = tx.update(gradients, opt_state, compact_params)
    trainable_new = optax.apply_updates(compact_params, updates)
    metrics = {"loss": loss, "grad_norm": optax.global_norm(gradients),
               "valid_action_fraction": jnp.mean(batch[2].astype(jnp.float32))}
    return trainable_new, opt_state_new, metrics
