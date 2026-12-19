"""Distribution-independent stochastic CVaR optimization and certification."""
import numpy as np
from time import perf_counter
from .convex import tail_average,solve_smooth_dual
from .storage import write_json,read_json

def solve(costs,alpha,cfg,seed,checkpoint,x0=None):
    start=perf_counter();o=cfg['optimization'];gen=np.random.default_rng(seed)
    x=costs.mean_optimizer() if x0 is None else np.clip(x0,0,costs.upper)
    h=costs.values_gradients(x)[0];t=float(np.quantile(h,1-alpha));best,_=tail_average(h,alpha)
    bx=x.copy();avg=x.copy();step=0;seconds=0.
    if checkpoint.exists():
        s=read_json(checkpoint)
        if s['size']!=costs.size or s['alpha']!=alpha: raise ValueError('SGD checkpoint mismatch')
        x=np.array(s['x']);t=s['t'];bx=np.array(s['best_x']);best=s['best'];avg=np.array(s['average']);step=s['step'];seconds=s['seconds'];gen.bit_generator.state=s['rng']
    for j in range(step,o['steps']):
        ids=gen.integers(costs.size,size=min(o['batch'],costs.size))
        h,g=costs.subset(ids).values_gradients(x);w=(h>t).astype(float)
        gx=w@g/(alpha*len(ids));gt=1-w.mean()/alpha
        eta=o['learning_rate']/np.sqrt(1+j/100)
        x=np.clip(x-eta*gx,0,costs.upper);t-=eta*20*gt
        avg+=(x-avg)/(j+1)
        if (j+1)%o['checkpoint_every']==0 or j+1==o['steps']:
            for candidate in (x,avg):
                v,_=tail_average(costs.values_gradients(candidate)[0],alpha)
                if v<best: best=v;bx=candidate.copy()
            write_json(checkpoint,dict(size=costs.size,alpha=alpha,x=x,t=t,best_x=bx,best=best,average=avg,step=j+1,rng=gen.bit_generator.state,seconds=seconds+perf_counter()-start))
    sgd_best=best
    # Explicit deterministic finishing step: not misreported as SGD-only convergence.
    if o['polish']:
        out=solve_smooth_dual(costs,alpha,x0=bx,atol=o['gap_tolerance'],rtol=0)
        bx=out['x'];best=out['objective'];gap=out['gap'];converged=out['converged']
    else:
        gap=None;converged=False
    h=costs.values_gradients(bx)[0]
    return dict(x=bx,objective=best,threshold=float(np.quantile(h,1-alpha)),optimization_converged=converged,
        optimization_gap=gap,sgd_objective=sgd_best,polished=o['polish'],steps=o['steps'],seconds=seconds+perf_counter()-start)

def tail_se(values,alpha):
    t=float(np.quantile(values,1-alpha));v=t+np.maximum(values-t,0)/alpha
    return float(v.std(ddof=1)/np.sqrt(len(v)))
