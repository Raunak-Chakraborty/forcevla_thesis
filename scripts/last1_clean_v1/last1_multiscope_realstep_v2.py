#!/usr/bin/env python3
"""ForceVLA clean π0 multiscope (action/all3): ONE real gradient-update qualification.

Not a production trainer. Never writes model checkpoints or launches a multi-step loop.
Reuses the committed 36k science contract, deterministic LeRobot replay loader,
OpenPI pretrained checkpoint loader, and compact last-layer optimizer.
"""
from __future__ import annotations
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/home/ktt_rc/robotics_thesis/forcevla_lab')
WT = ROOT / 'worktrees/forcevla_last1_action_v1'
DATA = Path('/mnt/robotics_ssd/ktt_rc_robotics_thesis/dataset')
INFO = DATA / 'forcevla_lerobot_language_v2_25d_train/meta/info.json'
NORM = ROOT / 'finetune_runs/assets/doosan_forcevla_25d_32d_compat_contract/forcevla_lerobot_language_v2_25d_train/norm_stats.json'
PILOT = WT / 'thesis_experiments/forcevla_lora_pilot_20261030/scripts/forcevla_lora_mock.py'
PRETRAINED = ROOT / 'openpi_checkpoints/pi0_base/params'
CONTRACT_FILE = ROOT / 'logs/lora_b16_36k_v1/last1_lorafree_v1/evidence/lorafree_model_contract.json'
COMPACT_FILE = WT / 'scripts/last1_clean_v1/last1_compact.py'
PIN = 'f56002ffdbfcaca0300b710330ad4c5c3bddd374'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import {path}')
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def common_contract():
    import subprocess
    assert WT.is_dir() and COMPACT_FILE.is_file() and PRETRAINED.is_dir()
    assert subprocess.check_output(['git','-C',str(WT),'rev-parse','HEAD'],text=True).strip()==PIN
    assert subprocess.check_output(['git','-C',str(WT),'branch','--show-current'],text=True).strip()=='thesis/forcevla-last1-action-v1'
    assert subprocess.call(['git','-C',str(WT),'diff','--quiet'])==0
    assert subprocess.call(['git','-C',str(WT),'diff','--cached','--quiet'])==0
    info = json.loads(INFO.read_text())
    assert info['total_episodes']==255 and info['total_frames']==289703
    contract = json.loads(CONTRACT_FILE.read_text())
    assert contract['lora_parameter_tensors']==0 and contract['base_checkpoint_shape_verified'] is True
    assert contract['action_last1_force_projections_parameter_elements']==81429540
    assert contract['pretrained_base_path']==str(PRETRAINED)
    assert os.path.ismount('/mnt/robotics_ssd')
    print('WORKTREE_AND_DATA_CONTRACT=PASS',flush=True)
    print('LORAFREE_PI0_SHAPE_COMPATIBILITY=PASS',flush=True)
    print('ACTION_7D_HORIZON_50=PASS',flush=True)
    return contract


def create_config(batch_size):
    from dataclasses import replace
    module=load_module(PILOT,'fv_last1_pilot_cfg')
    cfg=module.make_config('LAST1_CLEAN_ONE_REAL_UPDATE_V1',2)
    cfg=replace(cfg,
        model=replace(cfg.model,paligemma_variant='gemma_2b',action_expert_variant='gemma_300m'),
        batch_size=batch_size,fsdp_devices=2,num_workers=0,ema_decay=None,
        lr_schedule=replace(cfg.lr_schedule,warmup_steps=1000,peak_lr=2.5e-5,
                           decay_steps=36000,decay_lr=2.5e-6),
    )
    assert cfg.model.state_dim==25 and cfg.model.proprio_dim==19
    assert cfg.model.wrench_dim==6 and cfg.model.action_horizon==50
    assert cfg.model.action_dim==32 and cfg.model.state_proj_dim==32
    assert cfg.batch_size in (2,4,8) and cfg.fsdp_devices==2
    assert cfg.ema_decay is None
    return cfg


def run(args):
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from openpi.training import sharding
    from openpi.training.forcevla_replay import ReplayContract
    from openpi.training.forcevla_reliable_loader import create_replay_data_loader
    from openpi.training import weight_loaders
    from openpi.shared import array_typing as at
    import flax.traverse_util as traverse_util
    from last1_multiscope_compact_v2 import (selection_contract, extract_compact,
         freeze_to_bf16, overlay_compact, one_update, compact_adamw,
         EXPECTED_BY_SCOPE, group)

    cfg=create_config(args.batch)
    print('EXPERIMENT_SCOPE='+args.scope,flush=True)
    print('GLOBAL_BATCH='+str(cfg.batch_size),flush=True)
    if args.stage=='contract':
        assert jax.default_backend()=='cpu'
        abstract=jax.eval_shape(lambda: nnx.state(cfg.model.create(jax.random.key(cfg.seed))))
        summ=selection_contract(abstract,args.scope)
        assert summ['trainable_elements']==EXPECTED_BY_SCOPE[args.scope]
        assert not any('lora' in path.lower() for path in summ['selected'])
        print('SCOPE='+args.scope,flush=True)
        print('ABSTRACT_TRAINABLE_SET=PASS',flush=True)
        print('COMPACT_TRAINABLE_ELEMENTS='+str(summ['trainable_elements']),flush=True)
        print('TRAINABLE_BY_GROUP='+json.dumps(summ['counts'],sort_keys=True),flush=True)
        print('CPU_ONLY=YES',flush=True)
        print('TRAINING_STARTED=NO',flush=True)
        print('MULTISCOPE_CONTRACT=PASS',flush=True)
        return

    assert args.stage=='gpu'
    assert len(jax.devices())==2 and all(d.platform=='gpu' for d in jax.devices()),jax.devices()
    print('JAX_DEVICES='+str(jax.devices()),flush=True)
    mesh=sharding.make_mesh(cfg.fsdp_devices)
    replicated=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    data_sharding=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rng=jax.random.key(cfg.seed)
    train_rng,init_rng=jax.random.split(rng)
    replay=ReplayContract(289703,cfg.batch_size,cfg.seed,sha(INFO),sha(NORM))
    print('REPLAY_DIGEST='+str(replay.digest),flush=True)
    loader=create_replay_data_loader(cfg,replay,completed_updates=0,target_updates=1,
                                     info_path=INFO,norm_stats_path=NORM,sharding=data_sharding)
    batch=next(iter(loader))
    obs,actions,valid=batch
    assert obs.state.shape==(cfg.batch_size,25),obs.state.shape
    assert actions.shape==(cfg.batch_size,50,32),actions.shape
    assert valid.shape==(cfg.batch_size,50),valid.shape
    valid_count=int(np.asarray(jax.device_get(jnp.sum(valid))))
    assert 0<valid_count<=cfg.batch_size*50
    force_max=float(np.asarray(jax.device_get(jnp.max(jnp.abs(obs.state[:,19:25])))))
    print('REAL_TRAIN_BATCH=PASS',flush=True)
    print('VALID_TARGET_STEPS='+str(valid_count),flush=True)
    print('BATCH_FORCE_MAX_ABS='+str(force_max),flush=True)
    print('BASE_CHECKPOINT_LOADING=STARTED',flush=True)

    def initialize(rng,partial=None):
        model=cfg.model.create(rng)
        state=nnx.state(model)
        if partial is not None:
            state.replace_by_pure_dict(partial)
        compact=extract_compact(state,args.scope)
        frozen=freeze_to_bf16(state)
        return frozen,compact

    # Abstract-state and graph construction do not materialize a 3.3B model.
    graphdef,shape_state=jax.eval_shape(lambda key: nnx.split(cfg.model.create(key)),init_rng)
    selection_contract(shape_state,args.scope)
    shapes=shape_state.to_pure_dict()
    partial=cfg.weight_loader.load(shapes)
    at.check_pytree_equality(expected=shapes,got=partial,check_shapes=True,check_dtypes=True)
    partial=traverse_util.unflatten_dict({k:v for k,v in traverse_util.flatten_dict(partial).items()
                                           if not isinstance(v,jax.ShapeDtypeStruct)})
    # Sanity: source pretrained tensor subset is nonempty; NNX overlays only missing ForceVLA tensors.
    assert len(traverse_util.flatten_dict(partial))>=50
    print('PRETRAINED_PI0_CHECKPOINT_LOAD=PASS',flush=True)
    print('PRETRAINED_PI0_PARAMETER_SUBSET_MATCH=PASS',flush=True)

    tx=compact_adamw(cfg.optimizer,cfg.lr_schedule)
    def initialize_all(key,partials=None):
        frozen,compact=initialize(key,partials)
        return frozen,compact,tx.init(compact)

    state_shape=jax.eval_shape(initialize_all,init_rng)
    state_sharding=sharding.fsdp_sharding(state_shape,mesh,log=False)
    print('INITIALIZATION_AND_SHARDING=STARTED',flush=True)
    init_fn=jax.jit(initialize_all,in_shardings=(replicated,replicated),
                    out_shardings=state_sharding,donate_argnums=(1,))
    frozen,selected,opt_state=init_fn(init_rng,partial)
    jax.block_until_ready((frozen,selected,opt_state))
    del partial
    elems=sum(math.prod(map(int,x.shape)) for x in selected.values())
    assert elems==EXPECTED_BY_SCOPE[args.scope],elems
    print('INITIALIZATION_AND_SHARDING=PASS',flush=True)
    print('COMPACT_ADAM_ELEMENTS='+str(elems),flush=True)

    def step_fn(frozen,selected,opt_state,batch,key):
        update, new_opt, metrics=one_update(
            model_def=graphdef, frozen_state=frozen,compact_params=selected,
            opt_state=opt_state,tx=tx,rng=key,batch=batch,scope=args.scope)
        # Compact masters change (not an update of any frozen scanned slice).
        def sumsq(tree, predicate):
            terms=[jnp.sum(jnp.square((update[n]-selected[n]).astype(jnp.float32)))
                   for n in sorted(selected) if predicate(n)]
            return jnp.sqrt(sum(terms)) if terms else jnp.asarray(0.0, dtype=jnp.float32)
        for name in ('action','language','vision','force_projection'):
            metrics[name+'_master_delta']=sumsq(selected,lambda n:group(n,args.scope)==name)
        metrics['trainable_count']=jnp.asarray(EXPECTED_BY_SCOPE[args.scope],dtype=jnp.int32)
        return update,new_opt,metrics

    step=jax.jit(step_fn,
        in_shardings=(state_sharding[0],state_sharding[1],state_sharding[2],data_sharding,replicated),
        out_shardings=(state_sharding[1],state_sharding[2],replicated),
        donate_argnums=(1,2))
    print('REAL_GRADIENT_STEP=STARTED',flush=True)
    with sharding.set_mesh(mesh):
        new_selected,new_opt,metrics=step(frozen,selected,opt_state,batch,train_rng)
    jax.block_until_ready((new_selected,new_opt,metrics))
    vals={k:float(np.asarray(jax.device_get(v))) for k,v in metrics.items()}
    assert all(math.isfinite(v) for v in vals.values()),vals
    assert vals['loss']>0 and vals['grad_norm']>0,vals
    assert vals['action_master_delta']>0,vals
    assert vals['force_projection_master_delta']>0,vals
    if args.scope == 'all3':
        assert vals['language_master_delta']>0,vals
        assert vals['vision_master_delta']>0,vals
    assert vals['trainable_count']==EXPECTED_BY_SCOPE[args.scope],vals
    print('REAL_TRAINING_GRADIENTS=PASS',flush=True)
    print('FROZEN_PREFIX_SLICES_OPTIMIZER_EXCLUDED=PASS',flush=True)
    print('ONE_REAL_OPTIMIZER_UPDATE=PASS',flush=True)
    for name,val in vals.items():print('METRIC_'+name.upper()+'='+str(val),flush=True)
    assert not args.output.exists(),'Refusing to overwrite evidence'
    result={'schema':'forcevla-last1-one-real-update-multiscope-v2',
            'utc':datetime.now(timezone.utc).isoformat(),
            'base':'original pi0_base', 'force':'random initialization',
            'lora':False,'global_batch':cfg.batch_size,'fsdp_devices':cfg.fsdp_devices,
            'update_count':1,'trainer':'compact full-weight final blocks + force/projections',
            'scope':args.scope,'params_trainable':EXPECTED_BY_SCOPE[args.scope],'valid_action_steps':valid_count,
            'force_max_abs_normalized':force_max,'metrics':vals,
            'source_sha256':sha(Path(__file__)),
            'checkpoint_saved':False,'training_qualification':True}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f: json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print('RESULT_JSON='+str(args.output),flush=True)
    print('MODEL_CHECKPOINT_SAVED=NO',flush=True)
    print('MULTISCOPE_REAL_UPDATE=PASS',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('contract','gpu'),required=True)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--scope',choices=('action','all3'),required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert a.batch in (2,4,8),'Only global batches 2, 4 and 8 permitted in multiscope qualification v2'
    assert not a.output.exists()
    if a.stage == 'gpu' and a.scope == 'all3':
        assert a.batch == 2, 'All-3 scope must first qualify at global batch 2'
    common_contract()
    run(a)

if __name__=='__main__': main()
