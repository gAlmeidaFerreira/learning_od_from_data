# Observation layer: the researcher's score Y of each text. Continuous score only for now:
# Y = x + e, e ~ N(0, σ_o² I). The score error e never reaches the neighbours, who react to x.

import numpy as np

from src.config import ModelParams


def require_continuous_observation(params: ModelParams) -> None:
    """Raise unless params.observation is 'continuous' (ordinal is planned, anything else is an error)."""
    if params.observation == "ordinal":
        raise NotImplementedError("Ordinal observation is not implemented yet")
    if params.observation != "continuous":
        raise ValueError(f"Unsupported observation: {params.observation!r}")


def observe(x: np.ndarray, params: ModelParams, rng: np.random.Generator) -> np.ndarray:
    """Researcher's scores of the texts: continuous Y = x + e, e ~ N(0, σ_o² I)."""
    require_continuous_observation(params)
    return x + rng.normal(0.0, params.score_noise_sd, size=x.shape)


def gaussian_obs_loglik(y: np.ndarray, x: np.ndarray, params: ModelParams) -> np.ndarray:
    """Elementwise log N(y; x, σ_o²), not summed; y and x broadcast against each other."""
    require_continuous_observation(params)
    score_var = params.score_noise_sd**2
    return -0.5 * ((y - x) ** 2 / score_var + np.log(2 * np.pi * score_var))


def obs_loglik_given_opinion(y: np.ndarray, x: np.ndarray, params: ModelParams) -> np.ndarray:
    """log p(Y_t | x_t), one value per particle.

    Sum over observed agents (non-NaN y) of log N(y_i; x_i, σ_o²).
    y: (n,); x: (N, n). Returns (N,), zeros if no agent posted.
    """
    require_continuous_observation(params)
    observed = ~np.isnan(y)
    if not observed.any():
        return np.zeros(x.shape[:-1])
    return np.sum(gaussian_obs_loglik(y[observed], x[..., observed], params), axis=-1)
