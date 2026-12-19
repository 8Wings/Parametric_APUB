"""Resumable matched-bootstrap experiments. No existing runs are modified."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from apubexp.models import get_model
from apubexp.storage import rng,write_json,read_json,save_npz,load_npz,file_hash,fingerprint,environment,locked
from apubexp.optimize import tail_se
from apubexp.convex import tail_average
from methods import REGISTRY
from solver import solve
ROOT=Path(__file__).resolve().parent
_STATE=None
METHODS=('pb_apub','wlb_apub')

def initialize(data,weights,reference,cfg,n,instance,method):
    global _STATE
    _STATE=(data,weights,reference,cfg,n,instance,method)

def draw_chunk(bounds):
    data,weights,reference,cfg,n,instance,method=_STATE
    model=get_model(cfg['model']);lo,hi=bounds
    arrays=[];diagnostics=[];sampling=0.;fitting=0.
    for b in range(lo,hi):
        try:
            value,d,secs,fitsecs=REGISTRY[method].draw(data,weights,reference,cfg,n,instance,b,model)
        except Exception as exc:
            raise RuntimeError(f'{method}, family={cfg["family"]}, replication={instance}, N={n}, bootstrap draw={b+1}: {exc}. Saved chunks are retained; no draw was discarded.') from exc
        arrays.append(value);sampling+=secs;fitting+=fitsecs
        if d is not None:diagnostics.append(d)
    packed={k:np.stack([a[k] for a in arrays]) for k in model.parameter_names}
    return lo,hi,packed,diagnostics,sampling,fitting

def run_case(family,n,levels,workers,root,method,instance=1,smoke=False,prepare_only=False,max_bootstrap=5000,config=None,input_base=None):
    cfg=json.loads(json.dumps(config)) if config is not None else json.loads((ROOT/f'configs/{family}.json').read_text());cfg['N']=n;cfg['B_pool']=max_bootstrap
    if smoke:
        cfg['B_pool']=8;cfg['bootstrap_increment']=4;cfg['optimization']['steps']=20;cfg['optimization']['checkpoint_every']=10
    cfg['apub']['stages']=list(range(cfg['bootstrap_increment'],cfg['B_pool']+1,cfg['bootstrap_increment']))
    if not cfg['apub']['stages'] or cfg['apub']['stages'][-1]!=cfg['B_pool']:raise ValueError('Budget must be a positive multiple of the bootstrap increment')
    folder=Path(root)/family/f'{instance:04d}'/f'N{n}'/method
    base=Path(input_base) if input_base is not None else ROOT/'inputs'/family;dp=base/f'{instance:04d}'/f'D{n}.npz';rp=base/f'{instance:04d}'/f'reference_N{n}.npz'
    origin=read_json(base/'source_run.json');model=get_model(cfg['model'])
    source={str(p.relative_to(ROOT)):file_hash(p) for p in sorted(list(ROOT.glob('*.py'))+list((ROOT/'methods').glob('*.py'))+list((ROOT/'apubexp').rglob('*.py'))) if not any(x in p.relative_to(ROOT).parts for x in ('runs','tests','__pycache__'))}
    input_hashes={'data':file_hash(dp),'truth':file_hash(base/f'{instance:04d}'/'truth.npz')}
    input_hashes['reference']=file_hash(rp)
    identity=dict(config=cfg,method=method,replication=instance,smoke=smoke,inputs=input_hashes,source=source,environment=environment())
    rid=fingerprint(identity)
    with locked(folder):
        manifest=folder/'manifest.json'
        if manifest.exists():
            if read_json(manifest)!=identity:raise ValueError('Inputs/config/code/runtime changed. Use a new --run directory.')
        else:write_json(manifest,identity)
        ip=folder/'input.npz'
        if not ip.exists():
            data=load_npz(dp,origin['run_id'])['demand'];weights=np.empty((0,0));reference={};ref_seconds=0.
            if method in REGISTRY:
                meta=read_json(rp.with_suffix('.json'))
                if meta['source_sha256']!=file_hash(rp) or meta['data_sha256']!=file_hash(dp):raise ValueError('Original fit/data provenance mismatch')
                old=load_npz(rp,meta['run_id']);reference={f'ref_{k}':old[k] for k in model.parameter_names};ref_seconds=float(old['seconds'])
            start=time.perf_counter()
            if method=='wlb_apub':
                e=rng(cfg,2,instance).exponential(size=(cfg['B_pool'],cfg['master_N']))[:,:n];weights=e/e.sum(1,keepdims=True)
            weight_seconds=time.perf_counter()-start
            truth=load_npz(base/f'{instance:04d}'/'truth.npz',origin['run_id'])
            save_npz(ip,rid,input_hashes,data=data,weights=weights,weight_generation_seconds=weight_seconds,reference_fit_seconds=ref_seconds,**reference,**{k:truth[k] for k in model.parameter_names})
        if prepare_only:return
        inp=load_npz(ip,rid,input_hashes);data=inp['data'];weights=inp['weights'];reference={k:inp['ref_'+k] for k in model.parameter_names}
        inputs={'input':file_hash(ip)}
        truthcost=model.costs({k:inp[k] for k in model.parameter_names},cfg['economics'])
        oracle=float(truthcost.values_gradients(truthcost.mean_optimizer())[0][0])
        initialize(data,weights,reference,cfg,n,instance,method)
        pool=ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(data,weights,reference,cfg,n,instance,method))
        try:
            for gamma in levels:
                resultpath=folder/f'gamma_{gamma:g}'/'result.json'
                if resultpath.exists():
                    if read_json(resultpath)['run_id']!=rid:raise ValueError('Result identity mismatch')
                    print(f'Reused {family} rep={instance} N={n} {method} gamma={gamma}',flush=True);continue
                history=[];prev=None;stable=0;started=time.perf_counter();new_draws=0
                for B in cfg['apub']['stages']:
                    start=time.perf_counter();chunk=min(10,cfg['bootstrap_increment']);bounds=[(b,min(b+chunk,B)) for b in range(0,B,chunk)]
                    pending=[(lo,hi) for lo,hi in bounds if not (folder/'bootstrap'/f'{lo:05d}-{hi:05d}.npz').exists()]
                    generated=map(draw_chunk,pending) if pool is None else (f.result() for f in as_completed([pool.submit(draw_chunk,b) for b in pending]))
                    for lo,hi,arr,ds,sampling,fitting in generated:
                        save_npz(folder/'bootstrap'/f'{lo:05d}-{hi:05d}.npz',rid,inputs,**arr,diagnostics=json.dumps(ds),sampling_worker_seconds=sampling,fitting_worker_seconds=fitting)
                        new_draws+=hi-lo
                        if hi%100==0 or hi==B:print(f'{family} rep={instance} N={n} {method}: cached through {hi}; stage target {B}',flush=True)
                    generation_wall=time.perf_counter()-start
                    parts=[load_npz(folder/'bootstrap'/f'{lo:05d}-{hi:05d}.npz',rid,inputs) for lo,hi in bounds]
                    sp=folder/f'gamma_{gamma:g}'/f'stage_{B}.json'
                    if sp.exists():
                        out=read_json(sp)
                        if out['run_id']!=rid:raise ValueError('Stage identity mismatch')
                    else:
                        start=time.perf_counter()
                        costs=model.costs({k:np.concatenate([p[k] for p in parts]) for k in model.parameter_names},cfg['economics'])
                        oracle_setup=time.perf_counter()-start
                        out=solve(costs,1-gamma,cfg,int(rng(cfg,5,instance,n,round(gamma*10000),B).integers(2**31-1)),sp.with_suffix('.sgd.json'),None if prev is None else prev['x'])
                        out.update(B=B,run_id=rid,tail_se=tail_se(costs.values_gradients(out['x'])[0],1-gamma),new_ensemble_wall_seconds=generation_wall,oracle_setup_seconds=oracle_setup)
                        if prev is not None:
                            out['x_change']=float(np.max(np.abs(np.asarray(out['x'])-np.asarray(prev['x']))))
                            out['fixed_x_change']=abs(tail_average(costs.values_gradients(prev['x'])[0],1-gamma)[0]-prev['objective'])
                        del costs
                        write_json(sp,out)
                    a=cfg['apub'];good=(prev is not None and out['optimization_converged'] and B*(1-gamma)+1e-10>=a['min_tail'] and out['x_change']<=a['x_tolerance'] and out['fixed_x_change']<=a['value_tolerance'] and out['tail_se']<=a['mc_se_tolerance'])
                    stable=stable+1 if good else 0;history.append(out);prev=out
                    print(f'{family} rep={instance} N={n} {method} gamma={gamma:g} B={B} gap={out["optimization_gap"]:.5g} SE={out["tail_se"]:.4g} stable={stable}',flush=True)
                    if not out['optimization_converged'] or stable>=a['stable_stages']:break
                actual=float(truthcost.values_gradients(out['x'])[0][0])
                status='converged' if stable>=a['stable_stages'] else 'bootstrap_budget_exhausted'
                if not out['optimization_converged']:status='optimization_not_converged'
                write_json(resultpath,dict(run_id=rid,method=method,family=family,instance=instance,N=n,gamma=gamma,B=B,status=status,smoke_only=cfg.get('smoke_only',False),x=out['x'],objective=out['objective'],true_cost=actual,oracle_cost=oracle,regret=actual-oracle,covered=out['objective']>=actual,stages=history,new_draws_this_invocation=new_draws,invocation_wall_seconds=time.perf_counter()-started,workers=workers if pool else 1,sampling_worker_seconds=sum(float(p['sampling_worker_seconds']) for p in parts),fitting_worker_seconds=sum(float(p['fitting_worker_seconds']) for p in parts),shared_reference_fit_seconds=float(inp['reference_fit_seconds']),shared_weight_generation_seconds=float(inp['weight_generation_seconds'])))
        finally:
            if pool:pool.shutdown(wait=True,cancel_futures=True)