"""Generate the fixed populations and nested training samples; refit using training observations only."""
from pathlib import Path
import json,time
import numpy as np
from apubexp.models import get_model
from apubexp.storage import rng,save_npz,load_npz,write_json,read_json,file_hash
ROOT=Path(__file__).resolve().parent

def prepare(run,cfg,rid,episodes,ns,fit=True):
    base=Path(run)/'inputs';base.mkdir(parents=True,exist_ok=True);model=get_model(cfg['model'])
    meta=base/'source_run.json'
    if meta.exists():
        if read_json(meta)['run_id']!=rid:raise ValueError('Input run identity mismatch')
    else:write_json(meta,dict(run_id=rid,config=cfg))
    truth=model.truth(cfg)
    for i in episodes:
        folder=base/f'{i:04d}'
        tp=folder/'truth.npz'
        if not tp.exists():
            save_npz(tp,rid,{},**truth)
        else:
            saved=load_npz(tp,rid,{})
            for k in model.parameter_names:
                np.testing.assert_allclose(saved[k],truth[k],rtol=1e-12,atol=1e-12)
        # Simulate once per replication, independent of worker count and subset order.
        master=model.sample(truth,cfg['master_N'],rng(cfg,1,i))
        for n in ns:
            arr=master[:n]
            dp=folder/f'D{n}.npz'
            deps={'truth':file_hash(tp)}
            if dp.exists():
                arr_saved=load_npz(dp,rid,deps)['demand']
                np.testing.assert_allclose(arr_saved,arr,rtol=1e-12,atol=1e-12)
                arr=arr_saved
            else:
                save_npz(dp,rid,deps,demand=arr)
            rp=folder/f'reference_N{n}.npz';side=rp.with_suffix('.json')
            if not fit:continue
            if rp.exists():
                v=load_npz(rp,rid,{'data':file_hash(dp)})
                # Recover an interrupted sidecar write without repeating a fit.
                if side.exists():
                    meta=read_json(side)
                    if meta['source_sha256']!=file_hash(rp) or meta['data_sha256']!=file_hash(dp):raise ValueError('Reference provenance mismatch')
                else:write_json(side,dict(run_id=rid,source_sha256=file_hash(rp),data_sha256=file_hash(dp)))
            else:
                start=time.perf_counter();theta,diag=model.fit_reference(arr,cfg,int(rng(cfg,3,i,n).integers(2**31-1)))
                if not diag['converged']:raise RuntimeError(f'Original fit failed for environment {i}, N={n}; no environment is discarded')
                save_npz(rp,rid,{'data':file_hash(dp)},**theta,diagnostic=json.dumps(diag),seconds=time.perf_counter()-start)
                write_json(side,dict(run_id=rid,source_sha256=file_hash(rp),data_sha256=file_hash(dp)))
            print(f'Prepared replication={i}, N={n}',flush=True)
