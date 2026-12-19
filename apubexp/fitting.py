"""Constrained weighted EM; training observations and weights only."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture

@dataclass
class Parameters:
    pi: np.ndarray
    mu: np.ndarray
    Sigma: np.ndarray

def log_components(data: np.ndarray, theta: Parameters) -> np.ndarray:
    """Stable log(pi_k * normal_density_k(x_n)), an N x K array."""
    n,d=data.shape
    out=np.empty((n,len(theta.pi)))
    for k in range(len(theta.pi)):
        chol=np.linalg.cholesky(theta.Sigma[k])
        residual=solve_triangular(chol,(data-theta.mu[k]).T,lower=True,check_finite=False)
        out[:,k]=(np.log(theta.pi[k])-.5*(d*np.log(2*np.pi)
                     +2*np.log(np.diag(chol)).sum()+(residual**2).sum(axis=0)))
    return out

def _floor_covariance(covariance: np.ndarray, floor: float) -> np.ndarray:
    eigenvalues,eigenvectors=np.linalg.eigh((covariance+covariance.T)/2)
    return (eigenvectors*np.maximum(eigenvalues,floor))@eigenvectors.T

def weighted_em(data, weights, initial, covariance_floor=.25, max_iter=1000, tol=1e-8):
    """Weighted E/M steps with a nondecreasing constrained likelihood.

    E: r_nk = pi_k phi_k(x_n) / sum_l pi_l phi_l(x_n).
    M: a_nk = lambda_n r_nk; s_k = sum_n a_nk.
       pi_k = s_k / sum_l s_l; mu_k = sum_n a_nk x_n / s_k.
       Sigma_k = sum_n a_nk (x_n-mu_k)(x_n-mu_k)' / s_k,
       then clip covariance eigenvalues from below at covariance_floor.
    """
    data=np.asarray(data,dtype=float)
    weights=np.asarray(weights,dtype=float)
    if (data.ndim!=2 or weights.shape!=(len(data),) or not np.isfinite(data).all()
            or not np.isfinite(weights).all() or (weights<0).any() or weights.sum()<=0):
        raise ValueError('Invalid data or observation weights.')
    if covariance_floor<=0 or max_iter<1 or tol<=0:
        raise ValueError('Covariance floor, iteration limit, and tolerance must be positive.')
    # Scaling every observation weight equally leaves the optimizer unchanged.
    weights=weights/weights.sum()
    theta=Parameters(initial.pi.copy(),initial.mu.copy(),
                     np.array([_floor_covariance(c,covariance_floor) for c in initial.Sigma]))
    logp=log_components(data,theta)
    normalizer=logsumexp(logp,axis=1)
    value=float(weights@normalizer)
    history=[value]
    converged=False
    status='max_iter'
    update=0
    for iteration in range(1,max_iter+1):
        responsibilities=np.exp(logp-normalizer[:,None])
        effective=responsibilities*weights[:,None]
        masses=effective.sum(axis=0)
        if masses.min()<1e-14:
            status='near_empty_component'
            break
        means=effective.T@data/masses[:,None]
        covariances=[]
        for k in range(len(masses)):
            residual=data-means[k]
            cov=(residual*effective[:,k,None]).T@residual/masses[k]
            covariances.append(_floor_covariance(cov,covariance_floor))
        candidate=Parameters(masses/masses.sum(),means,np.array(covariances))
        next_logp=log_components(data,candidate)
        next_normalizer=logsumexp(next_logp,axis=1)
        next_value=float(weights@next_normalizer)
        improvement=next_value-value
        if improvement < -1e-10*(1+abs(value)):
            status='likelihood_decrease'
            break  # Keep the previous, better parameter values.
        threshold=tol*(1+abs(value))
        theta,logp,normalizer,value=candidate,next_logp,next_normalizer,next_value
        history.append(value)
        update=iteration
        if abs(improvement)<=threshold:
            converged=True
            status='converged'
            break
    eigenvalues=np.linalg.eigvalsh(theta.Sigma)
    changes=np.diff(history)
    diagnostic=dict(converged=converged,status=status,iterations=update,
                    weighted_loglik=value,initial_weighted_loglik=history[0],
                    loglik_gain=value-history[0],minimum_loglik_increment=float(changes.min()) if len(changes) else 0.,
                    minimum_mixture_weight=float(theta.pi.min()),
                    minimum_covariance_eigenvalue=float(eigenvalues.min()),
                    covariance_eigenvalues_at_floor=int((eigenvalues<=covariance_floor*(1+1e-7)).sum()))
    return theta,diagnostic,np.array(history)

def align_components(theta,reference,data_scale):
    """Match labels to the data-fitted reference; never use true regime labels."""
    delta=(reference.mu[:,None,:]-theta.mu[None,:,:])/data_scale
    reference_index,fitted_index=linear_sum_assignment((delta**2).sum(axis=2))
    order=fitted_index[np.argsort(reference_index)]
    return Parameters(theta.pi[order],theta.mu[order],theta.Sigma[order])

def fit_reference(data,k,seed,covariance_floor,max_iter,tol,n_init):
    # Fit only D_N. sklearn provides a multi-start initialization; custom EM
    # refines it under the SAME eigenvalue constraint as the weighted fits.
    gm=GaussianMixture(n_components=k,covariance_type='full',n_init=n_init,
                       reg_covar=covariance_floor,max_iter=max_iter,tol=tol,
                       random_state=seed).fit(data)
    theta=Parameters(gm.weights_,gm.means_,gm.covariances_)
    theta,diag,_=weighted_em(data,np.ones(len(data)),theta,covariance_floor,max_iter,tol)
    order=np.argsort(-theta.mu[:,0],kind='stable')
    return Parameters(theta.pi[order],theta.mu[order],theta.Sigma[order]),diag
