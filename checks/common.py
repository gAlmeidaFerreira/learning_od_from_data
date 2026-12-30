# Helpers shared by the check scripts: paths, base config, output folders, parameter labels, λ profiles,
# the PMMH likelihood of the noise-driven per-agent particle filter, and summaries of posterior fits
# (Monte Carlo z of two posterior means, hidden-opinion RMSE and coverage).
# Figure helpers are in checks/plotting.py.

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np

from src.config import Config, ModelParams, load_config
from src.inference import InferenceConfig, effective_sample_size, split_rhat
from src.particle_filter import PerAgentNoise, draw_per_agent_noise, per_agent_pf_loglik_given_noise
from src.states import OpinionAccumulator

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG_PATH = REPO_ROOT / "configs" / "degroot_base.yaml"
INFERENCE_CONFIG_PATH = REPO_ROOT / "configs" / "inference_base.yaml"
CHECK_RESULTS_DIR = REPO_ROOT / "results" / "checks"   # each check writes to CHECK_RESULTS_DIR / <name>
PROFILE_WIDTH_DROP = 2.0             # profile width = range of λ within this many log-units of the maximum
BAND_SDS = 2.0                       # half-width, in sd, of the bands around estimated hidden opinions
PARAMETER_SYMBOLS = {"self_weight": r"\lambda", "process_noise_sd": r"\sigma_p", "score_noise_sd": r"\sigma_o"}
PARAMETER_LABELS = {"self_weight": "λ", "process_noise_sd": "σ_p", "score_noise_sd": "σ_o"}
ACCEPTANCE_RANGE = (0.15, 0.50)       # acceptance rates outside it suggest a badly scaled proposal
INTERVAL_LEVEL = 0.95                # level of the credible intervals in tables, figures and summaries
# The parameters plus the total noise τ² = σ_p² + σ_o² and the score-noise share f = σ_o²/τ²
QUANTITY_LABELS = {**PARAMETER_LABELS, "total_noise_var": "τ²", "score_noise_share": "f"}
QUANTITY_SYMBOLS = {**PARAMETER_SYMBOLS, "total_noise_var": r"\tau^2", "score_noise_share": "f"}
QUANTITY_NAMES = tuple(QUANTITY_LABELS)


def load_base_config() -> Config:
    """The baseline config (configs/degroot_base.yaml); each check saves the config it uses next to its results."""
    return load_config(BASE_CONFIG_PATH)


def describe_dataset(config: Config) -> str:
    """One line with the dataset's size and noise levels, printed at the top of each check."""
    return (f"Dataset: n = {config.network.n_agents}, T = {config.simulation.T}, "
            f"σ_p = {config.model.process_noise_sd}, σ_o = {config.model.score_noise_sd}")


def with_model_params(config: Config, **changes: float) -> Config:
    """Copy of config with some model parameters changed, e.g. with_model_params(config, score_noise_sd=0.2)."""
    return replace(config, model=replace(config.model, **changes))


DrawNoise = Callable[[np.random.Generator], PerAgentNoise]


@overload
def per_agent_pf_loglik_function(
    config: Config, dataset: dict, inference_config: InferenceConfig, return_filtered: Literal[False] = False
) -> tuple[Callable[[ModelParams, PerAgentNoise], float], DrawNoise]: ...


@overload
def per_agent_pf_loglik_function(
    config: Config, dataset: dict, inference_config: InferenceConfig, return_filtered: Literal[True]
) -> tuple[Callable[[ModelParams, PerAgentNoise], tuple[float, dict]], DrawNoise]: ...


def per_agent_pf_loglik_function(
    config: Config, dataset: dict, inference_config: InferenceConfig, return_filtered: bool = False
) -> tuple[Callable[[ModelParams, PerAgentNoise], Any], DrawNoise]:
    """(loglik_fn(params, u), draw_noise(rng)) for the noise-driven per-agent PF, as pseudo_marginal_mh takes them.

    N and the input mode come from inference_config.pmmh. With return_filtered, loglik_fn returns
    (loglik, filtered) as needed with an OpinionAccumulator.
    """
    y, W = dataset["y"], dataset["W"]
    n_steps, n_agents = y.shape

    def loglik_fn(params, noise):
        return per_agent_pf_loglik_given_noise(y, W, params, config.simulation, noise, return_filtered,
                                               input_mode=inference_config.pmmh.input_mode)

    def draw_noise(rng):
        return draw_per_agent_noise(n_steps, inference_config.pmmh.n_particles, n_agents, rng)

    return loglik_fn, draw_noise


def derived_quantities(params: np.ndarray) -> np.ndarray:
    """(..., 5) array of QUANTITY_NAMES from a (..., 3) array of (λ, σ_p, σ_o)."""
    process_var, score_var = params[..., 1] ** 2, params[..., 2] ** 2
    total_noise_var = process_var + score_var
    return np.concatenate(
        [params, np.stack([total_noise_var, score_var / total_noise_var], axis=-1)], axis=-1)


def summarise_posterior(chain_params: list[np.ndarray]) -> dict[str, dict]:
    """Per quantity: mean, sd and 95% interval of the pooled chains, ESS summed over chains, split R-hat.

    chain_params holds one (n_draws, 3) array of (λ, σ_p, σ_o) per chain, after burn-in.
    """
    chain_draws = [derived_quantities(params) for params in chain_params]
    pooled_draws = np.concatenate(chain_draws)
    summary = {}
    for column, name in enumerate(QUANTITY_NAMES):
        draws = pooled_draws[:, column]
        low, high = np.quantile(draws, [(1 - INTERVAL_LEVEL) / 2, (1 + INTERVAL_LEVEL) / 2])
        summary[name] = {
            "mean": draws.mean(), "sd": draws.std(ddof=1), "low": low, "high": high,
            "ess": sum(effective_sample_size(chain[:, column]) for chain in chain_draws),
            "rhat": split_rhat([chain[:, column] for chain in chain_draws]),
        }
    return summary


def acceptance_warning(acceptance: float) -> str:
    """" (!)" if a post-burn-in acceptance rate is outside ACCEPTANCE_RANGE, else ""; a warning only."""
    low, high = ACCEPTANCE_RANGE
    return "" if low <= acceptance <= high else " (!)"


def monte_carlo_z(row: dict, reference_row: dict) -> float:
    """Difference of two posterior means / its Monte Carlo s.e.; each row has "mean", "sd" and "ess"."""
    monte_carlo_se = np.hypot(reference_row["sd"] / np.sqrt(reference_row["ess"]), row["sd"] / np.sqrt(row["ess"]))
    return (row["mean"] - reference_row["mean"]) / monte_carlo_se


def state_summary(accumulator: OpinionAccumulator, true_opinions: np.ndarray) -> dict:
    """RMSE against the true x, coverage of ±BAND_SDS sd, and the parameter share of the variance."""
    mean, var = accumulator.result()
    state_var = accumulator.sum_var / accumulator.count       # average filtered variance
    return {
        "rmse": float(np.sqrt(np.mean((mean - true_opinions) ** 2))),
        "coverage": float(np.mean(np.abs(true_opinions - mean) <= BAND_SDS * np.sqrt(var))),
        "parameter_share": float(1.0 - state_var.sum() / var.sum()),
        "median_sd": float(np.median(np.sqrt(var))),
    }


def self_weight_profile(
    loglik_of_params: Callable[[ModelParams], float], model_params: ModelParams, grid: np.ndarray
) -> np.ndarray:
    """Log-likelihood over a grid of λ values, all other model parameters as in model_params.

    loglik_of_params maps model parameters to a log-likelihood; for a particle filter it should
    create its own rng from a fixed seed, so every grid point uses common random numbers.
    """
    return np.array([loglik_of_params(replace(model_params, self_weight=self_weight)) for self_weight in grid])


def profile_width(grid: np.ndarray, profile: np.ndarray, drop: float = PROFILE_WIDTH_DROP) -> float:
    """Range of λ where the profile is within `drop` of its maximum (linear interpolation at the edges).

    If the profile never falls that far on one side, the grid edge is used, so the width is a lower bound.
    """
    peak_index = int(np.argmax(profile))
    level = profile[peak_index] - drop

    left_index = peak_index
    while left_index > 0 and profile[left_index - 1] >= level:
        left_index -= 1
    if left_index == 0:
        left_edge = grid[0]
    else:
        fraction = (profile[left_index] - level) / (profile[left_index] - profile[left_index - 1])
        left_edge = grid[left_index] - fraction * (grid[left_index] - grid[left_index - 1])

    right_index = peak_index
    while right_index < grid.size - 1 and profile[right_index + 1] >= level:
        right_index += 1
    if right_index == grid.size - 1:
        right_edge = grid[-1]
    else:
        fraction = (profile[right_index] - level) / (profile[right_index] - profile[right_index + 1])
        right_edge = grid[right_index] + fraction * (grid[right_index + 1] - grid[right_index])

    return float(right_edge - left_edge)
