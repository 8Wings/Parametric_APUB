"""Fixed 20-product correlated Gaussian-mixture demand design."""
import numpy as np
DEFAULT_K=3

def case_parameters(K: int = DEFAULT_K) -> dict:
    """Return the designed 20-product population for K=2 or K=3 components."""
    K = _integer(K, 'K')
    if K not in (2, 3):
        raise ValueError('This case design supports K=2 and K=3.')
    names = [
        'Whole milk', 'Plain yogurt', 'Cheddar cheese', 'Butter', 'Cream',
        'Oat milk', 'Soy yogurt', 'Plant-based cheese', 'Plant-based spread', 'Oat cream',
        'Coffee beans', 'Ground coffee', 'Instant coffee', 'Coffee capsules', 'Ready-to-drink coffee',
        'Black tea', 'Green tea', 'Herbal tea', 'Oolong tea', 'Ready-to-drink tea',
    ]
    groups = ['Dairy']*5 + ['Plant-based alternatives']*5 + ['Coffee']*5 + ['Tea']*5
    base = np.array([160,135,120,115,105,150,125,110,105,100,
                     145,130,115,125,155,140,125,110,105,150], dtype=float)
    if K == 2:
        offset = np.repeat([10., -10., 8., -8.], 5)
        means = np.stack([base+offset, base-1.5*offset])
        weights = np.array([.6, .4])
        sd_multipliers = np.array([1., 1.2])
        regime_names = ['Dairy/coffee-leaning', 'Plant-based/tea-leaning']
    else:
        weights = np.array([.4, .35, .25])
        offsets = np.repeat(np.array([[15., -15., 12., -12.],
                                      [-15., 15., -12., 12.],
                                      [0., 0., 0., 0.]]), 5, axis=1)
        # Center the regime shifts so the unconditional mean stays at base.
        offsets -= weights @ offsets
        means = base[None, :] + offsets
        sd_multipliers = np.array([1., 1.2, .85])
        regime_names = ['Dairy/coffee-leaning', 'Plant-based/tea-leaning', 'Balanced']
    scale = np.array([1.,.95,1.05,.9,.85,1.05,.9,1.,.85,.95,
                      1.,.95,1.05,.9,1.1,1.,.9,.95,.85,1.05])
    # Seven independent standard-normal factors: common market, two signed
    # preference factors, and one factor for each of the four product groups.
    loadings = np.zeros((20, 7))
    loadings[:, 0] = 4.
    loadings[:5, 1] = 7.
    loadings[5:10, 1] = -7.
    loadings[10:15, 2] = 6.
    loadings[15:, 2] = -6.
    for j in range(20):
        loadings[j, 3+j//5] = 4.
    loadings *= scale[:, None]
    noise = 6.*scale
    covariance_1 = loadings @ loadings.T + np.diag(noise**2)
    covariances = np.stack([v**2*covariance_1 for v in sd_multipliers])
    population_mean = weights @ means
    centered = means-population_mean
    population_covariance = (np.einsum('k,kij->ij', weights, covariances)
                             + np.einsum('k,ki,kj->ij', weights, centered, centered))
    population_correlation = population_covariance / np.sqrt(
        np.outer(np.diag(population_covariance), np.diag(population_covariance)))
    return dict(
        K=K, regime_names=regime_names, component_sd_multipliers=sd_multipliers,
        product_ids=[f'P{j+1:02d}' for j in range(20)],
        products=[dict(id=f'P{j+1:02d}', name=names[j], group=groups[j]) for j in range(20)],
        mixture_weights=weights, means=means, covariances=covariances,
        component_1_loadings=loadings, component_1_idiosyncratic_sd=noise,
        component_2_sd_multiplier=1.2, population_mean=population_mean,
        population_covariance=population_covariance, population_correlation=population_correlation,
    )

def _integer(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer.')
    if value < minimum:
        raise ValueError(f'{name} must be at least {minimum}.')
    return int(value)

def _draw_demand(n: int, rng: np.random.Generator, parameters: dict) -> np.ndarray:
    """Keep draw order identical to the original fixed-case generator."""
    K = len(parameters['mixture_weights'])
    labels = rng.choice(K, size=n, p=parameters['mixture_weights'])
    standard = rng.standard_normal((n, 20))
    demand = np.empty((n, 20))
    for k in range(K):
        mask = labels == k
        demand[mask] = (standard[mask] @ np.linalg.cholesky(parameters['covariances'][k]).T
                        + parameters['means'][k])
    return demand
