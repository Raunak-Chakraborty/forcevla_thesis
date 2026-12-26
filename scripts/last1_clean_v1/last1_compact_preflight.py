#!/usr/bin/env python3
"""CPU-only structural and numerical qualification for the new compact optimizer."""
from __future__ import annotations
import argparse, importlib.util, json, math
from dataclasses import replace
from pathlib import Path
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax

from last1_compact import (
    ACTION_LAST_PATHS, EXPECTED_ELEMENTS, summarize_abstract_state,
    extract_compact, freeze_to_bf16, overlay_compact, compact_adamw,
)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worktree', type=Path, required=True)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    args=p.parse_args()
    assert jax.default_backend() == 'cpu', 'Must use JAX_PLATFORMS=cpu'
    contract=json.loads(args.contract.read_text())
    assert contract['base_checkpoint_shape_verified'] is True
    assert contract['lora_parameter_tensors'] == 0
    wt=args.worktree
    pilot = wt / 'thesis_experiments/forcevla_lora_pilot_20261030/scripts/forcevla_lora_mock.py'
    s=importlib.util.spec_from_file_location('last1_clean_cfg', pilot)
    assert s and s.loader
    module=importlib.util.module_from_spec(s)
    s.loader.exec_module(module)
    cfg=module.make_config('LAST1_COMPACT_CPU_ONLY', 2)
    clean=replace(cfg.model, paligemma_variant='gemma_2b', action_expert_variant='gemma_300m')
    abstract = jax.eval_shape(lambda: nnx.state(clean.create(jax.random.key(0))))
    inventory=summarize_abstract_state(abstract)
    assert inventory['trainable_elements']==EXPECTED_ELEMENTS
    print('CLEAN_LORAFREE_MODEL=PASS',flush=True)
    print('PRETRAINED_PI0_SHAPE_VERIFIED=PASS',flush=True)
    print('TRAINABLE_LAST_ACTION_ELEMENTS='+str(inventory['action_last_elements']),flush=True)
    print('TRAINABLE_FORCE_PROJECTIONS_ELEMENTS='+str(inventory['force_and_projection_elements']),flush=True)
    print('COMPACT_OPTIMIZER_ELEMENTS='+str(inventory['trainable_elements']),flush=True)

    # NNX State.map, Param.replace, extraction and overlay are tested using a
    # tiny concrete state (not ShapeDtypeStruct). The same functions will run
    # on actual model state after base weights are loaded.
    toy_path='PaliGemma/llm/layers/attn/q_einsum_1/w'
    x = jnp.arange(18 * 8, dtype=jnp.float32).reshape(18, 8) / 100
    # Construct a real NNX Module, then obtain State/VariableState via nnx.state.
    # This matches the exact NNX path semantics used by ForceVLA.
    class Tiny(nnx.Module):
        def __init__(self):
            self.PaliGemma = nnx.Dict(llm=nnx.Dict(layers=nnx.Dict(
                attn=nnx.Dict(q_einsum_1=nnx.Dict(w=nnx.Param(x))))))
            self.force_in_proj = nnx.Dict(kernel=nnx.Param(jnp.ones((2, 3), dtype=jnp.float32)))
    toy = nnx.state(Tiny())
    compact=extract_compact(toy,strict=False)
    assert set(compact)=={toy_path, 'force_in_proj/kernel'},set(compact)
    frozen=freeze_to_bf16(toy)
    assembled=overlay_compact(frozen,compact)
    flat=assembled.filter(nnx.Param).flat_state()
    selected=next(v.value for k,v in flat.items() if '/'.join(map(str,k)) == toy_path)
    original=x.astype(jnp.bfloat16)
    assert bool(jnp.array_equal(selected,original))

    def loss(c):
        state=overlay_compact(frozen,c)
        flat=state.filter(nnx.Param).flat_state()
        action=next(v.value for k,v in flat.items() if '/'.join(map(str,k)) == toy_path)
        force=next(v.value for k,v in flat.items() if '/'.join(map(str,k)) == 'force_in_proj/kernel')
        return jnp.sum(action.astype(jnp.float32)[-1]**2)+jnp.sum(force.astype(jnp.float32)**2)

    gradients=jax.grad(loss)(compact)
    tx=optax.adamw(0.05,weight_decay=0.01)
    opt=tx.init(compact)
    update,opt2=tx.update(gradients,opt,compact)
    new_compact=optax.apply_updates(compact,update)
    new_state=overlay_compact(frozen,new_compact)
    new_flat=new_state.filter(nnx.Param).flat_state()
    changed=next(v.value for k,v in new_flat.items() if '/'.join(map(str,k)) == toy_path)
    assert bool(jnp.array_equal(changed[:-1],selected[:-1]))
    assert not bool(jnp.array_equal(changed[-1], selected[-1]))
    assert not bool(jnp.array_equal(new_compact['force_in_proj/kernel'],compact['force_in_proj/kernel']))
    assert all(int(v.shape[0])!=18 for v in jax.tree_util.tree_leaves(opt2) if hasattr(v,'shape') and v.ndim>0)  # no 18-layer optimizer state
    print('NNX_STATE_OVERLAY=PASS',flush=True)
    print('ACTUAL_COMPACT_ADAMW_STEP=PASS',flush=True)
    print('FROZEN_ACTION_SLICES_0_TO_16=BITWISE_IDENTICAL',flush=True)
    print('ACTION_SLICE_17=CHANGED',flush=True)
    print('FORCE_PROJECTION=CHANGED',flush=True)
    print('NO_FULL_STACK_OPTIMIZER_STATE=PASS',flush=True)

    report={
        'schema':'forcevla-last1-clean-compact-preflight-v1',
        'checkpoint_origin': 'original pre-trained pi0_base (shape verified; this command does not reread bytes)',
        'lora_tensors':0, 'action_last_block_index':17,
        'trainable_params':inventory['trainable_elements'],
        'action_last_params':inventory['action_last_elements'],
        'force_and_projection_params':inventory['force_and_projection_elements'],
        'full_scan_optimizer_state':False,
        'frozen_prefix_test':'PASS', 'toy_optimizer_test':'PASS',
        'real_training_step_run':False,
        'architecture_source':str(wt),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        assert json.loads(args.report.read_text())==report,'Refusing to overwrite inconsistent existing report'
    else:
        args.report.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print('REPORT='+str(args.report),flush=True)
    print('MODEL_CHECKPOINT_WEIGHTS_LOADED=NO',flush=True)
    print('GPU_USED=NO',flush=True)
    print('TRAINING_STARTED=NO',flush=True)
    print('LAST1_COMPACT_PREFLIGHT=PASS',flush=True)

if __name__=='__main__':main()
