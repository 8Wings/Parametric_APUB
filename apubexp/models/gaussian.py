"""All Gaussian-mixture-specific estimation and expected-cost operations."""
import numpy as np
from ..fitting import Parameters,fit_reference,weighted_em,align_components
from ..population import case_parameters,_draw_demand
from ..convex import GaussianCosts,Mixture

class Model:
    name='gaussian_mixture'
    parameter_names=('pi','mu','Sigma')
    def truth(self,cfg):
        t=case_parameters(3)
        return dict(pi=t['mixture_weights'],mu=t['means'],Sigma=t['covariances'])
    def sample(self,theta,n,generator):
        return _draw_demand(n,generator,dict(mixture_weights=theta['pi'],means=theta['mu'],covariances=theta['Sigma']))
    def transform(self,data): return data
    def fit_reference(self,data,cfg,seed):
        e=cfg['em']
        t,d=fit_reference(self.transform(data),3,seed,e['covariance_floor'],e['max_iter'],e['tol'],e['base_starts'])
        return dict(pi=t.pi,mu=t.mu,Sigma=t.Sigma),d
    def fit_weighted(self,data,weights,reference,cfg,generator):
        data=self.transform(data);e=cfg['em'];reference=Parameters(**reference)
        candidates=[];diagnostics=[]
        for s in range(e['bootstrap_starts']):
            initial=reference
            if s:
                perturb=np.array([np.linalg.cholesky(c)@generator.standard_normal(data.shape[1]) for c in reference.Sigma])
                pi=reference.pi*np.exp(.25*generator.standard_normal(3))
                initial=Parameters(pi/pi.sum(),reference.mu+.5*perturb,reference.Sigma.copy())
            t,d,_=weighted_em(data,weights,initial,e['covariance_floor'],e['max_iter'],e['tol'])
            if not d['converged']:
                t,d,_=weighted_em(data,weights,t,e['covariance_floor'],4*e['max_iter'],e['tol'])
            if not d['converged']:
                t,d,_=weighted_em(data,weights,t,e['covariance_floor'],4*e['max_iter'],e['tol'])
                d['continuation_used']=True
            candidates.append(t);diagnostics.append(d)
        best=int(np.argmax([d['weighted_loglik'] for d in diagnostics]))
        t=align_components(candidates[best],reference,np.maximum(data.std(0),1e-8))
        if not diagnostics[best]['converged']: raise RuntimeError('Weighted EM did not converge; no draw silently removed.')
        return dict(pi=t.pi,mu=t.mu,Sigma=t.Sigma),dict(selected=diagnostics[best],starts=diagnostics)
    def costs(self,arrays,economics):
        if arrays['pi'].ndim==1: arrays={k:v[None] for k,v in arrays.items() if k in ('pi','mu','Sigma')}
        models=[Mixture(w,m,c) for w,m,c in zip(arrays['pi'],arrays['mu'],arrays['Sigma'])]
        return Costs(models,economics['purchase'],economics['price'],economics['salvage'])

class Costs(GaussianCosts):
    def subset(self,indices):
        obj=object.__new__(Costs)
        obj.weights=self.weights[indices];obj.means=self.means[indices];obj.sd=self.sd[indices]
        obj.c,obj.p,obj.s=self.c,self.p,self.s
        obj.size=len(indices);obj.dimension=self.dimension;obj.upper=self.upper
        return obj
