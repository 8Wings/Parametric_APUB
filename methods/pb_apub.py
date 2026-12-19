"""Classical parametric bootstrap: simulate N joint observations from the fitted model, refit, then aggregate."""
import time
import numpy as np
from apubexp.storage import rng

def draw(data,weights,reference,cfg,n,instance,b,model):
    start=time.perf_counter();sample=model.sample(reference,n,rng(cfg,20,instance,n,b));w=np.full(n,1/n)
    sampling=time.perf_counter()-start;start=time.perf_counter()
    theta,diagnostic=model.fit_weighted(sample,w,reference,cfg,rng(cfg,4,instance,n,b))
    return theta,diagnostic,sampling,time.perf_counter()-start

def run(run,cfg,rid,i,n,levels,kappas,workers=1,method='pb_apub'):
    from bootstrap_engine import run_case
    from pathlib import Path
    run_case(cfg['family'],n,levels,workers,Path(run)/'bootstrap',method,instance=i,max_bootstrap=cfg['B_pool'],config=cfg,input_base=Path(run)/'inputs')
