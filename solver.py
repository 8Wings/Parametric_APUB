"""Shared stochastic solver, with a certified convex fallback."""
from time import perf_counter
from apubexp.optimize import solve as stochastic_solve
from apubexp.convex import solve_apub

def solve(costs,tail,cfg,seed,checkpoint,x0=None):
    start=perf_counter()
    if tail==1.:
        import numpy as np
        x=costs.mean_optimizer();values=costs.values_gradients(x)[0];v=float(values.mean())
        return dict(x=x,objective=v,threshold=float(values.min()),optimization_converged=True,optimization_gap=0.,sgd_objective=v,polished=False,steps=0,seconds=perf_counter()-start,current_invocation_seconds=perf_counter()-start,cutting_plane_iterations=0)
    out=stochastic_solve(costs,tail,cfg,seed,checkpoint,x0)
    out['cutting_plane_iterations']=0
    if not out['optimization_converged']:
        refined=solve_apub(costs,tail,x0=out['x'],atol=cfg['optimization']['gap_tolerance'],rtol=0,max_iter=2000)
        if refined['objective']<out['objective']:
            out['x']=refined['x'];out['objective']=refined['objective']
        # The cutting-plane bound is valid for any feasible incumbent.
        gap=max(0.,out['objective']-refined['lower_bound'])
        out['optimization_gap']=gap;out['optimization_converged']=gap<=cfg['optimization']['gap_tolerance']
        out['cutting_plane_iterations']=refined['iterations']
    out['current_invocation_seconds']=perf_counter()-start
    return out
