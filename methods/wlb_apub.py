"""Dirichlet weighted-likelihood bootstrap, then upper-average optimization."""
import time
import numpy as np
from apubexp.storage import rng

def draw(data,weights,reference,cfg,n,instance,b,model):
    start=time.perf_counter();sample=data;w=weights[b]
    sampling=time.perf_counter()-start;start=time.perf_counter()
    theta,diagnostic=model.fit_weighted(sample,w,reference,cfg,rng(cfg,4,instance,n,b))
    return theta,diagnostic,sampling,time.perf_counter()-start

def run(run,cfg,rid,i,n,levels,kappas,workers=1,method='wlb_apub'):
    from bootstrap_engine import run_case
    from pathlib import Path
    run_case(cfg['family'],n,levels,workers,Path(run)/'bootstrap',method,instance=i,max_bootstrap=cfg['B_pool'],config=cfg,input_base=Path(run)/'inputs')
