"""Analytic costs and certified finite-ensemble APUB solver."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.optimize import brentq, minimize, linprog
from scipy.special import ndtr, ndtri, expit

@dataclass
class Mixture:
    weights: np.ndarray
    means: np.ndarray
    covs: np.ndarray

    def sample(self, n, rng):
        labels = rng.choice(len(self.weights), size=n, p=self.weights)
        out = np.empty((n, self.means.shape[1]))
        for k in range(len(self.weights)):
            mask = labels == k
            out[mask] = rng.multivariate_normal(self.means[k], self.covs[k], mask.sum())
        return out

class GaussianCosts:
    def __init__(self, models, purchase, price, salvage):
        self.weights = np.stack([m.weights for m in models])
        self.means = np.stack([m.means for m in models])
        self.sd = np.sqrt(np.stack([np.diagonal(m.covs, axis1=-2, axis2=-1) for m in models]))
        self.c, self.p, self.s = [np.broadcast_to(np.asarray(v, float), (self.means.shape[-1],)).copy()
                                  for v in (purchase, price, salvage)]
        if not np.all((self.p > self.c) & (self.c > self.s)):
            raise ValueError('Require price > purchase > salvage coordinatewise.')
        self.size, _, self.dimension = self.means.shape
        critical = (self.p-self.c)/(self.p-self.s)
        # Above every component critical fractile, every scenario cost is increasing.
        self.upper = np.maximum(1., np.max(self.means + self.sd*ndtri(critical), axis=(0, 1)))

    def values_gradients(self, x):
        delta = np.asarray(x)[None, None, :] - self.means
        z = delta/self.sd
        cdf = ndtr(z)
        pdf = np.exp(-0.5*z*z)/np.sqrt(2*np.pi)
        excess = delta*cdf + self.sd*pdf
        costs = np.sum(self.weights[:, :, None]*excess, axis=1) @ (self.p-self.s) - (self.p-self.c) @ x
        grad = np.sum(self.weights[:, :, None]*cdf, axis=1)*(self.p-self.s) - (self.p-self.c)
        return costs, grad

    def mean_optimizer(self, model_weights=None):
        model_weights = np.full(self.size, 1/self.size) if model_weights is None else np.asarray(model_weights)
        if abs(model_weights.sum()-1) > 1e-9 or model_weights.min() < 0:
            raise ValueError("Model weights must be probabilities.")
        x = np.zeros(self.dimension)
        for j in range(self.dimension):
            def derivative(v):
                z = (v-self.means[:, :, j])/self.sd[:, :, j]
                return ((model_weights @ (self.weights*ndtr(z)).sum(axis=1))*(self.p[j]-self.s[j])
                        - (self.p[j]-self.c[j]))
            if derivative(0.) < 0:
                x[j] = brentq(derivative, 0., self.upper[j] + 1e-7)
        return x

def tail_average(values, alpha):
    """Exact discrete upper-tail CVaR, including fractional mass at the quantile."""
    if not 0 < alpha <= 1:
        raise ValueError('alpha must be in (0,1].')
    b = len(values)
    order = np.argsort(-values, kind='stable')
    mass = alpha*b
    take = np.clip(mass-np.arange(b), 0., 1.)/mass
    weights = np.zeros(b)
    weights[order] = take
    return float(weights @ values), weights

def _capped_probabilities(raw, alpha):
    """Project to {q: sum q=1, 0<=q<=1/(alpha B)} to numerical precision."""
    b=len(raw)
    if alpha==1:
        return np.full(b,1/b)
    cap=1/(alpha*b)
    lo,hi=float(raw.min()-cap),float(raw.max())
    for _ in range(100):
        shift=(lo+hi)/2
        q=np.clip(raw-shift,0.,cap)
        if q.sum()>1:
            lo=shift
        else:
            hi=shift
    q=np.clip(raw-(lo+hi)/2,0.,cap)
    residual=1-q.sum()
    room=cap-q if residual>=0 else q
    if room.sum()>0:
        q+=residual*room/room.sum()
    return q

def solve_smooth_dual(costs, alpha, x0=None, atol=1e-5, rtol=1e-7):
    """Smooth continuation with an exact-objective primal/dual gap certificate.

    For any capped probability q, min_x sum_b q_b H_b(x) is a global lower
    bound on min_x APUB(x). This inner problem separates into scalar quantiles.
    Smooth optimization only proposes decisions and dual weights; convergence
    is accepted solely when the unsmoothed primal/dual gap meets tolerance.
    """
    start=perf_counter()
    if not 0<alpha<=1:
        raise ValueError('alpha must be in (0,1].')
    x=costs.mean_optimizer() if x0 is None else np.clip(x0,0.,costs.upper)
    if alpha==1:
        x=costs.mean_optimizer()
        value=float(costs.values_gradients(x)[0].mean())
        return dict(x=x,objective=value,lower_bound=value,gap=0.,iterations=0,
                    converged=True,seconds=perf_counter()-start,stages=0)
    values=costs.values_gradients(x)[0]
    value,_=tail_average(values,alpha)
    tolerance=atol+rtol*abs(value)
    target=max(1e-10,tolerance*alpha/(4*np.log(2)))
    tau=max(float(np.std(values))*.1,target)
    z=np.r_[x,np.quantile(values,1-alpha)]
    best,best_x,lower=value,x.copy(),-np.inf
    iterations=0
    stages=0
    stage_messages=[]
    while stages<12:
        def smooth(z):
            h,g=costs.values_gradients(z[:-1])
            v=(h-z[-1])/tau
            probabilities=expit(v)/(alpha*costs.size)
            objective=z[-1]+tau*np.logaddexp(0.,v).sum()/(alpha*costs.size)
            gradient=np.r_[probabilities@g,1-probabilities.sum()]
            return float(objective),gradient
        result=minimize(smooth,z,jac=True,method='L-BFGS-B',
                        bounds=[(0.,u) for u in costs.upper]+[(None,None)],
                        options={'ftol':1e-14,'gtol':1e-8,'maxiter':2000,'maxls':50})
        iterations+=result.nit
        stages+=1
        stage_messages.append(str(result.message))
        z=result.x
        h=costs.values_gradients(z[:-1])[0]
        value,_=tail_average(h,alpha)
        if value<best:
            best,best_x=value,z[:-1].copy()
        # Rebalance the soft tail at the current decision, then enforce dual feasibility.
        margin=tau*(40+abs(np.log(alpha))+abs(np.log1p(-alpha)))
        t=brentq(lambda t: expit((h-t)/tau).sum()-alpha*costs.size,
                 float(h.min()-margin),float(h.max()+margin),xtol=1e-12)
        q=_capped_probabilities(expit((h-t)/tau)/(alpha*costs.size),alpha)
        weighted_x=costs.mean_optimizer(q)
        bound=float(q@costs.values_gradients(weighted_x)[0])
        lower=max(lower,bound)
        if lower>best+1e-6*(1+abs(best)):
            raise RuntimeError('Invalid primal/dual bounds.')
        if best-lower<=atol+rtol*abs(best):
            break
        if tau<=target:
            # Return an honest nonconvergence flag rather than claiming smoothing solved APUB.
            break
        tau=max(target,tau*.1)
    return dict(x=best_x,objective=best,lower_bound=lower,gap=max(0.,best-lower),
                iterations=iterations,converged=best-lower<=atol+rtol*abs(best),
                seconds=perf_counter()-start,stages=stages,stage_messages=stage_messages)


def solve_apub(costs, alpha, x0=None, atol=1e-5, rtol=1e-7, max_iter=1500):
    """Supporting-plane LP algorithm; gap bounds apply to the fixed ensemble only."""
    start = perf_counter()
    d = costs.dimension
    x = np.clip(costs.upper/2 if x0 is None else x0, 0., costs.upper)
    rows, rhs = [], []
    best, lower, best_x = np.inf, -np.inf, x.copy()
    for iteration in range(1, max_iter+1):
        values, gradients = costs.values_gradients(x)
        value, tail = tail_average(values, alpha)
        grad = tail @ gradients
        if value < best:
            best, best_x = value, x.copy()
        rows.append(np.r_[grad, -1.])
        rhs.append(grad @ x-value)
        lp = linprog(np.r_[np.zeros(d), 1.], A_ub=np.asarray(rows), b_ub=rhs,
                     bounds=[(0., float(u)) for u in costs.upper]+[(None, None)], method='highs')
        if not lp.success:
            raise RuntimeError(lp.message)
        lower = float(lp.fun)
        if lower > best + 1e-6*(1+abs(best)):
            raise RuntimeError('Lower bound exceeds feasible value: inspect numerical tolerances.')
        if best-lower <= atol+rtol*abs(best):
            break
        x = lp.x[:d]
    return {'x': best_x, 'objective': best, 'lower_bound': lower,
            'gap': max(0., best-lower), 'iterations': iteration,
            'converged': best-lower <= atol+rtol*abs(best),
            'seconds': perf_counter()-start}
