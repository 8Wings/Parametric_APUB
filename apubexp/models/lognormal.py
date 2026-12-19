"""Three-component multivariate lognormal demand; parameters are on log scale."""
import numpy as np
from scipy.special import ndtr, ndtri, log_ndtr, logsumexp
from scipy.optimize import brentq
from .gaussian import Model as GaussianModel, Costs as GaussianCosts
from ..convex import Mixture
from ..population import case_parameters

class Model(GaussianModel):
    name = "lognormal_mixture"
    def transform(self, data):
        data = np.asarray(data, float)
        if not np.all(np.isfinite(data)) or np.any(data <= 0):
            raise ValueError("Lognormal demand observations must be finite and strictly positive.")
        return np.log(data)

    def truth(self, cfg):
        multiplier = float(cfg["lognormal"].get("truth_mean_multiplier",1.0))
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("truth_mean_multiplier must be finite and positive")
        raw = case_parameters(3)
        pi = raw["mixture_weights"]
        base = pi @ raw["means"]
        scale = cfg["lognormal"]["latent_scale"]
        cov = scale**2 * raw["covariances"]
        offset = scale * (raw["means"] - base)
        correction = logsumexp(np.log(pi)[:, None] + offset +
                              .5*np.diagonal(cov, axis1=-2, axis2=-1), axis=0)
        mu = np.log(base)[None, :] + offset - correction + np.log(multiplier)
        return dict(pi=pi, mu=mu, Sigma=cov)

    def sample(self, theta, n, generator):
        labels = generator.choice(len(theta["pi"]), n, p=theta["pi"])
        latent = np.empty((n, theta["mu"].shape[-1]))
        for k in range(len(theta["pi"])):
            mask = labels == k
            latent[mask] = generator.multivariate_normal(theta["mu"][k], theta["Sigma"][k], mask.sum())
        demand = np.exp(latent)
        if not np.all(np.isfinite(demand)):
            raise FloatingPointError("Nonfinite lognormal demand draw.")
        return demand

    def costs(self, arrays, economics):
        if arrays["pi"].ndim == 1:
            arrays = {k: v[None] for k,v in arrays.items() if k in self.parameter_names}
        models = [Mixture(w,m,c) for w,m,c in zip(arrays["pi"],arrays["mu"],arrays["Sigma"])]
        return Costs(models,economics["purchase"],economics["price"],economics["salvage"])


class Costs(GaussianCosts):
    def __init__(self, models, purchase, price, salvage):
        super().__init__(models,purchase,price,salvage)
        critical=(self.p-self.c)/(self.p-self.s)
        with np.errstate(over="raise",invalid="raise"):
            self.upper=np.maximum(1.,np.exp(np.max(self.means+self.sd*ndtri(critical),axis=(0,1))))
        if not np.all(np.isfinite(self.upper)):
            raise FloatingPointError("Nonfinite component-quantile inventory bound.")

    def values_gradients(self,x):
        x=np.asarray(x,float)
        if x.shape != (self.dimension,) or np.any(x < 0) or not np.all(np.isfinite(x)):
            raise ValueError("Inventory must be finite, nonnegative, and dimensionally valid.")
        positive=x>0
        logx=np.full(self.dimension,-np.inf)
        np.log(x,out=logx,where=positive)
        z=(logx[None,None,:]-self.means)/self.sd
        cdf=ndtr(z)
        # Log partial moment avoids separately exponentiating an enormous demand mean.
        logmoment=self.means+.5*self.sd**2+log_ndtr(z-self.sd)
        moment=np.exp(logmoment)
        excess=np.maximum(x[None,None,:]*cdf-moment,0.)
        costs=np.sum(self.weights[:,:,None]*excess,axis=1)@(self.p-self.s)-(self.p-self.c)@x
        grad=np.sum(self.weights[:,:,None]*cdf,axis=1)*(self.p-self.s)-(self.p-self.c)
        if not np.all(np.isfinite(costs)) or not np.all(np.isfinite(grad)):
            raise FloatingPointError("Nonfinite lognormal expected-cost evaluation.")
        return costs,grad

    def mean_optimizer(self,model_weights=None):
        w=np.full(self.size,1/self.size) if model_weights is None else np.asarray(model_weights)
        if w.shape!=(self.size,) or abs(w.sum()-1)>1e-9 or np.any(w<0):
            raise ValueError("Model weights must be probabilities.")
        critical=(self.p-self.c)/(self.p-self.s)
        x=np.zeros(self.dimension)
        for j in range(self.dimension):
            def f(v):
                if v==0:return -critical[j]
                cdf=ndtr((np.log(v)-self.means[:,:,j])/self.sd[:,:,j])
                return w@(self.weights*cdf).sum(axis=1)-critical[j]
            x[j]=brentq(f,0.,self.upper[j]+1e-7,xtol=1e-10)
        return x

    def subset(self,indices):
        obj=object.__new__(Costs)
        obj.weights=self.weights[indices];obj.means=self.means[indices];obj.sd=self.sd[indices]
        obj.c,obj.p,obj.s=self.c,self.p,self.s
        obj.size=len(indices);obj.dimension=self.dimension;obj.upper=self.upper
        return obj
