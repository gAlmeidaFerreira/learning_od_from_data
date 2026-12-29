# Coverage study over repeated datasets on the baseline network (plan 1.3): can the per-agent
# likelihoods separate process noise σ_p from expression noise σ_e? (report only, no assertions)
#   kalman_fv  exact MH, per-agent Kalman, "filtered_var" inputs      all datasets
#   kalman_f   exact MH, per-agent Kalman, "filtered" inputs          all datasets
#   joint      exact MH, joint Kalman (exact model)                   first n_joint datasets
#   pmmh       correlated PMMH, noise-driven per-agent PF             first n_pmmh datasets
# pmmh targets the same posterior as the Kalman method with its input mode, so their difference
# measures only the particle filter and the sampler. Besides λ, σ_p and σ_e the study follows the
# total noise τ² = σ_p² + σ_e² and the expression share f = σ_e²/τ².
#
# Every chain is one task and one file in <output>/fits, and tasks whose file exists are skipped, so
# an interrupted run resumes and the methods can be run separately. The summary reads all fits so far.
#
# Run from the repository root:
#   python -m checks.check_coverage [--quick] [--workers 8] [--methods kalman_fv kalman_f joint pmmh]

import os

# One BLAS thread per process: the chains run in parallel processes (see check_pmmh.py).
for blas_thread_variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(blas_thread_variable, "1")

import argparse
import csv
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.stats import binomtest

from checks.common import (
    ACCEPTANCE_RANGE,
    BASE_CONFIG_PATH,
    CHECK_RESULTS_DIR,
    INFERENCE_CONFIG_PATH,
    INTERVAL_LEVEL,
    QUANTITY_LABELS,
    QUANTITY_NAMES,
    QUANTITY_SYMBOLS,
    REPO_ROOT,
    acceptance_warning,
    derived_quantities,
    describe_dataset,
    load_base_config,
    monte_carlo_z,
    per_agent_pf_loglik_function,
    state_summary,
    summarise_posterior,
)
from checks.plotting import TRUE_VALUE_STYLE, mark_true_value, save_figure, style_axes
from src import kalman, model, simulate
from src.config import Config
from src.inference import (
    PARAMETER_NAMES,
    PARAMETERIZATIONS,
    InferenceConfig,
    MCMCConfig,
    Parameterization,
    check_keys,
    field_names,
    load_inference_config,
    pseudo_marginal_mh,
    to_unconstrained,
)
from src.neighbour_inputs import InputMode
from src.states import OpinionAccumulator

STUDY_CONFIG_PATH = REPO_ROOT / "configs" / "coverage_study.yaml"
OUTPUT_DIR = CHECK_RESULTS_DIR / "coverage"

METHODS = {                          # the order also keys the chains' random streams: append, do not reorder
    "kalman_fv": "per-agent Kalman, filtered_var",
    "kalman_f": "per-agent Kalman, filtered",
    "joint": "joint Kalman (exact)",
    "pmmh": "correlated PMMH, per-agent PF",
}
KALMAN_INPUT_MODES: dict[str, InputMode] = {"kalman_fv": "filtered_var", "kalman_f": "filtered"}
SLOWEST_FIRST = ("pmmh", "joint", "kalman_fv", "kalman_f")
METHOD_COLORS = {"kalman_fv": "#257de0", "kalman_f": "#00b894", "joint": "0.15", "pmmh": "#f47230"}
METHOD_MARKERS = {"kalman_fv": "o", "kalman_f": "s", "joint": "D", "pmmh": "^"}
FLAGGED_COLOR = "0.75"

QUICK_DATASETS, QUICK_JOINT, QUICK_PMMH = 5, 2, 2
QUICK_ITERATIONS, QUICK_BURN_IN = 3000, 1000
# Short chains never meet the study's convergence thresholds; looser ones let all figures appear.
QUICK_MIN_ESS, QUICK_MAX_RHAT = 20, 1.2


# ---------------------------------------------------------------------------------------------
# Study design

@dataclass(frozen=True)
class CoverageStudyConfig:
    """Design of the coverage study (configs/coverage_study.yaml)."""

    study_seed: int
    n_datasets: int
    n_joint: int
    n_pmmh: int
    chains_per_fit: int
    starts: list[dict[str, float]]
    levels: list[float]
    min_ess: float
    max_rhat: float
    parameterization: Parameterization
    mcmc_overrides: dict[str, dict[str, float]] = field(default_factory=dict)   # optional section

    def datasets_of(self, method: str) -> range:
        """Indices of the datasets fitted by method."""
        return range({"joint": self.n_joint, "pmmh": self.n_pmmh}.get(method, self.n_datasets))

    def chains_of(self, method: str) -> range:
        """Chain indices of one fit by method; the joint filter is slow and gets a single chain."""
        return range(1 if method == "joint" else self.chains_per_fit)

    def mcmc_of(self, method: str, mcmc_config: MCMCConfig) -> MCMCConfig:
        """The inference config's MCMC settings with this method's overrides applied."""
        return replace(mcmc_config, **self.mcmc_overrides.get(method, {}))


def load_study_config(path: Path) -> CoverageStudyConfig:
    """Load the study's YAML file, rejecting missing or unknown keys and inconsistent sizes."""
    with open(path) as file:
        raw = yaml.safe_load(file)
    if isinstance(raw, dict):
        raw.setdefault("mcmc_overrides", {})                  # the only optional key
    check_keys("top level", raw, field_names(CoverageStudyConfig))
    for index, start in enumerate(raw["starts"]):
        check_keys(f"starts[{index}]", start, set(PARAMETER_NAMES))
    if raw["parameterization"] not in PARAMETERIZATIONS:
        raise ValueError(f"parameterization must be one of {PARAMETERIZATIONS}, got {raw['parameterization']!r}")
    for section, names, allowed in [("mcmc_overrides", raw["mcmc_overrides"], set(METHODS))] + [
            (f"mcmc_overrides.{method}", overrides, field_names(MCMCConfig))
            for method, overrides in raw["mcmc_overrides"].items()]:
        if unknown := set(names) - allowed:
            raise ValueError(f"[{section}] unknown key(s): {', '.join(sorted(unknown))}")
    study = CoverageStudyConfig(**raw)
    if not study.n_pmmh <= study.n_joint <= study.n_datasets:
        raise ValueError("need n_pmmh <= n_joint <= n_datasets, so that every PMMH dataset also has a joint fit")
    if len(study.starts) < study.chains_per_fit:
        raise ValueError(f"chains_per_fit = {study.chains_per_fit} needs as many starts, got {len(study.starts)}")
    if INTERVAL_LEVEL not in study.levels:
        raise ValueError(f"levels must include {INTERVAL_LEVEL}")
    return study


def matching_kalman_method(inference_config: InferenceConfig) -> str:
    """The Kalman method with PMMH's input mode, hence with the same target posterior."""
    for method, input_mode in KALMAN_INPUT_MODES.items():
        if input_mode == inference_config.pmmh.input_mode:
            return method
    raise ValueError(f"pmmh.input_mode = {inference_config.pmmh.input_mode!r} has no matching Kalman method; "
                     f"use one of {sorted(KALMAN_INPUT_MODES.values())}")


def simulate_datasets(config: Config, study: CoverageStudyConfig) -> list[dict]:
    """The study's datasets, all on the network of the base config's seed."""
    network_rng, _ = simulate.make_rngs(config.seed)
    _, W = model.build_network(config.network, network_rng)
    dataset_seeds = np.random.SeedSequence(study.study_seed).spawn(study.n_datasets)
    return [simulate.simulate(config, W=W, rng=np.random.default_rng(seed)) for seed in dataset_seeds]


# ---------------------------------------------------------------------------------------------
# Fits: one task and one file per chain

@dataclass(frozen=True)
class ChainTask:
    """One chain: a dataset, a method, a starting point, and where to save the result."""

    dataset_index: int
    method: str
    chain: int
    path: Path


def planned_chains(study: CoverageStudyConfig, fits_dir: Path,
                   methods: tuple[str, ...] = SLOWEST_FIRST) -> list[ChainTask]:
    """All chains of the given methods, slowest methods first so that they do not finish last alone."""
    return [ChainTask(dataset_index, method, chain, fits_dir / f"dataset_{dataset_index:02d}_{method}_chain{chain}.npz")
            for method in SLOWEST_FIRST if method in methods
            for dataset_index in study.datasets_of(method) for chain in study.chains_of(method)]


def filtered_loglik_function(method: str, config: Config, dataset: dict, inference_config: InferenceConfig):
    """(loglik_fn(params, u), pseudo-marginal arguments) of a method; loglik_fn also returns the filtered
    means and variances of x that the OpinionAccumulator needs."""
    y, W = dataset["y"], dataset["W"]
    if method == "pmmh":
        loglik_fn, draw_noise = per_agent_pf_loglik_function(config, dataset, inference_config, return_filtered=True)
        return loglik_fn, {"draw_noise": draw_noise, "rho": inference_config.pmmh.rho}
    if method == "joint":
        n_agents = y.shape[1]

        def joint_loglik(params, noise):
            # The joint state is z = [x; s]: keep the means and the marginal variances of x.
            loglik, means, covs = kalman.kalman_loglik(y, W, params, config.simulation, return_filtered=True)
            variances = np.diagonal(covs, axis1=1, axis2=2)
            return loglik, {"filtered_mean": means[:, :n_agents], "filtered_var": variances[:, :n_agents]}

        return joint_loglik, {}

    def per_agent_loglik(params, noise):
        return kalman.per_agent_kalman_loglik(y, W, params, config.simulation, return_filtered=True,
                                              input_mode=KALMAN_INPUT_MODES[method])

    return per_agent_loglik, {}


def fit_settings(method: str, inference_config: InferenceConfig, study: CoverageStudyConfig) -> dict:
    """The settings stored in every fit file of a method, which later runs must match to reuse it."""
    mcmc_config = study.mcmc_of(method, inference_config.mcmc)
    settings = {"parameterization": study.parameterization, "n_iterations": mcmc_config.n_iterations,
                "burn_in": mcmc_config.burn_in}
    return settings | vars(inference_config.pmmh) if method == "pmmh" else settings


def run_chain(task: ChainTask, config: Config, dataset: dict, inference_config: InferenceConfig,
              study: CoverageStudyConfig) -> tuple[ChainTask, float]:
    """Run one chain and save it; returns the task and its runtime in seconds."""
    loglik_fn, pseudo_marginal = filtered_loglik_function(task.method, config, dataset, inference_config)
    # Keyed by (dataset, method, chain), so a chain does not depend on which others run, or when.
    chain_seed = np.random.SeedSequence(
        inference_config.seed, spawn_key=(task.dataset_index, list(METHODS).index(task.method), task.chain))
    accumulator = OpinionAccumulator(*dataset["y"].shape)
    mcmc_config = study.mcmc_of(task.method, inference_config.mcmc)
    start = to_unconstrained(replace(config.model, **study.starts[task.chain]), study.parameterization)
    result = pseudo_marginal_mh(loglik_fn, start, config.model, inference_config.priors, mcmc_config,
                                np.random.default_rng(chain_seed), accumulator=accumulator,
                                parameterization=study.parameterization, **pseudo_marginal)
    burn_in = mcmc_config.burn_in
    saved = {
        "params": result["params"][burn_in:], "loglik": result["loglik"][burn_in:],
        "acceptance": result["accepted"][burn_in:].mean(), "runtime_s": result["runtime_s"], **vars(accumulator),
        **fit_settings(task.method, inference_config, study),
    }
    # Write under another name and rename: an interrupted run then never leaves a half-written fit.
    partial_path = task.path.with_suffix(".partial")
    with open(partial_path, "wb") as file:
        np.savez(file, **saved)
    partial_path.replace(task.path)
    return task, result["runtime_s"]


def check_existing_fits(chain_tasks: list[ChainTask], inference_config: InferenceConfig,
                        study: CoverageStudyConfig) -> None:
    """Stop if a saved fit was made with other settings (see fit_settings) than the current configs."""
    mismatches = {}
    for task in chain_tasks:
        if task.method in mismatches or not task.path.exists():
            continue
        with np.load(task.path) as saved:
            # Fits saved before the parameterization was recorded all used "natural"; they do not
            # record their chain length either, so that is compared only where it is known.
            saved_settings = {"parameterization": "natural"} | {name: saved[name].item() for name in saved.files
                                                                if saved[name].ndim == 0}
        for name, current in fit_settings(task.method, inference_config, study).items():
            if saved_settings.get(name, current) != current:
                mismatches[task.method] = f"{name} = {saved_settings[name]!r}, but the configs now give {current!r}"
                break
    if mismatches:
        fits_dir = chain_tasks[0].path.parent
        raise SystemExit("Existing fit files were made with other settings:\n"
                         + "\n".join(f"  {method}: {mismatch}" for method, mismatch in mismatches.items())
                         + "\nMove these files elsewhere to keep them, or delete them, then run again:\n"
                         + "\n".join(f"  {fits_dir}/dataset_*_{method}_chain*.npz" for method in mismatches))


def run_missing_chains(chain_tasks: list[ChainTask], config: Config, datasets: list[dict],
                       inference_config: InferenceConfig, study: CoverageStudyConfig, n_workers: int) -> None:
    """Run every chain without a saved file, in parallel processes."""
    missing = [task for task in chain_tasks if not task.path.exists()]
    print(f"Chains: {len(chain_tasks)} requested, {len(chain_tasks) - len(missing)} already saved, "
          f"{len(missing)} to run on {n_workers} workers", flush=True)
    start_time = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = []
        for task in missing:
            dataset = {key: datasets[task.dataset_index][key] for key in ("y", "W")}   # all the workers need
            futures.append(pool.submit(run_chain, task, config, dataset, inference_config, study))
        for n_done, future in enumerate(as_completed(futures), start=1):
            task, runtime = future.result()
            print(f"  [{n_done}/{len(missing)}] dataset {task.dataset_index:02d} {task.method} chain {task.chain}: "
                  f"{runtime:.0f} s ({(time.perf_counter() - start_time) / 60:.1f} min elapsed)", flush=True)


# ---------------------------------------------------------------------------------------------
# Summaries

def true_quantities(config: Config) -> dict[str, float]:
    """True value of every quantity, from the base config (rounded to drop floating-point dust in labels)."""
    true_params = np.array([getattr(config.model, name) for name in PARAMETER_NAMES])
    return {name: float(f"{value:.10g}") for name, value in zip(QUANTITY_NAMES, derived_quantities(true_params))}


def pooled_accumulator(chains: list[dict]) -> OpinionAccumulator:
    """One accumulator holding the draws of all chains (its fields are sums, so they add up)."""
    pooled = OpinionAccumulator(*chains[0]["sum_mean"].shape)
    for field in vars(pooled):
        setattr(pooled, field, sum(chain[field] for chain in chains))
    return pooled


def summarise_fit(chains: list[dict], true_values: dict, true_opinions: np.ndarray, study: CoverageStudyConfig) -> dict:
    """Posterior summaries, convergence and accuracy of one (dataset, method) fit, its chains pooled."""
    chain_params = [chain["params"] for chain in chains]
    pooled_draws = derived_quantities(np.concatenate(chain_params))
    quantities = summarise_posterior(chain_params)
    for column, name in enumerate(QUANTITY_NAMES):
        draws, truth = pooled_draws[:, column], true_values[name]
        intervals = {level: np.quantile(draws, [(1 - level) / 2, (1 + level) / 2]) for level in study.levels}
        quantities[name] |= {
            "rank": np.mean(draws < truth),
            "covered": {level: bool(lower <= truth <= upper) for level, (lower, upper) in intervals.items()},
        }
    # Written as "not converged" so that a NaN ESS or R-hat (constant chain) is flagged too.
    converged = all(row["ess"] >= study.min_ess and row["rhat"] <= study.max_rhat for row in quantities.values())
    opinions = state_summary(pooled_accumulator(chains), true_opinions)
    return {
        "quantities": quantities, "flagged": not converged,
        "opinion_rmse": opinions["rmse"], "opinion_coverage": opinions["coverage"],
        "runtime_s": sum(float(chain["runtime_s"]) for chain in chains),
        "acceptance": np.mean([chain["acceptance"] for chain in chains]),
        # sd within each chain, averaged: how much the current state's log-likelihood estimate moves
        "loglik_sd": np.mean([chain["loglik"].std(ddof=1) for chain in chains]),
        "input_mode": str(chains[0].get("input_mode", "")),
    }


def load_fits(chain_tasks: list[ChainTask], datasets: list[dict], true_values: dict,
              study: CoverageStudyConfig) -> dict[str, dict[int, dict]]:
    """Summaries of every complete fit on disk, as fits[method][dataset_index]; methods without fits are left out."""
    chains_by_fit: dict[tuple[str, int], list[dict]] = {}
    for task in chain_tasks:
        if task.path.exists():
            with np.load(task.path) as saved:
                chains_by_fit.setdefault((task.method, task.dataset_index), []).append(dict(saved))
    fits: dict[str, dict[int, dict]] = {}
    for method in METHODS:
        for dataset_index in study.datasets_of(method):
            chains = chains_by_fit.get((method, dataset_index), [])
            if len(chains) == len(study.chains_of(method)):
                fits.setdefault(method, {})[dataset_index] = summarise_fit(
                    chains, true_values, datasets[dataset_index]["x"], study)
            elif chains:
                print(f"  incomplete fit left out: dataset {dataset_index:02d} {method} has {len(chains)} chain(s)")
    return fits


def summarise_method(method_fits: dict[int, dict], name: str, truth: float, study: CoverageStudyConfig) -> dict:
    """Coverage, bias and error of one quantity over a method's fits, flagged fits excluded."""
    used_fits = [fit for fit in method_fits.values() if not fit["flagged"]]
    row = {"true_value": truth, "n_fits": len(method_fits), "n_flagged": len(method_fits) - len(used_fits),
           "n_used": len(used_fits)}
    posteriors = [fit["quantities"][name] for fit in used_fits]

    def average(values) -> float:
        return float(np.mean(values)) if used_fits else float("nan")

    for level in study.levels:
        n_covered = sum(posterior["covered"][level] for posterior in posteriors)
        band = binomtest(n_covered, len(used_fits)).proportion_ci(0.95, method="wilson") if used_fits else None
        percent = f"{100 * level:g}"
        row[f"coverage_{percent}"] = average([posterior["covered"][level] for posterior in posteriors])
        row[f"coverage_{percent}_wilson_low"] = band.low if band else float("nan")
        row[f"coverage_{percent}_wilson_high"] = band.high if band else float("nan")
    errors = np.array([posterior["mean"] - truth for posterior in posteriors])
    row |= {
        "bias": average(errors), "rmse": np.sqrt(average(errors**2)),
        "mean_interval_width": average([posterior["high"] - posterior["low"] for posterior in posteriors]),
        "opinion_rmse": average([fit["opinion_rmse"] for fit in used_fits]),
        "opinion_coverage": average([fit["opinion_coverage"] for fit in used_fits]),
    }
    return row


def paired_rows(comparison: str, method: str, reference: str, fits: dict) -> list[dict]:
    """method minus reference on every dataset both have fitted, one row per dataset and quantity.

    Flagged fits are kept and marked, since z already accounts for a low ESS. z is a sampler check
    only when both methods target the same posterior (pmmh vs its matching Kalman method).
    """
    rows = []
    for dataset_index in sorted(fits.get(method, {}).keys() & fits.get(reference, {}).keys()):
        fit, reference_fit = fits[method][dataset_index], fits[reference][dataset_index]
        for name in QUANTITY_NAMES:
            posterior, reference_posterior = fit["quantities"][name], reference_fit["quantities"][name]
            low_difference = posterior["low"] - reference_posterior["low"]
            high_difference = posterior["high"] - reference_posterior["high"]
            rows.append({
                "comparison": comparison, "method": method, "reference": reference, "dataset": dataset_index,
                "quantity": name, "flagged": fit["flagged"], "reference_flagged": reference_fit["flagged"],
                "mean_difference": posterior["mean"] - reference_posterior["mean"],
                "z": monte_carlo_z(posterior, reference_posterior),
                "interval_width_difference": high_difference - low_difference,
                "low_difference": low_difference, "high_difference": high_difference,
                "ess_per_minute_ratio": (posterior["ess"] / fit["runtime_s"])
                                        / (reference_posterior["ess"] / reference_fit["runtime_s"]),
                "opinion_rmse": fit["opinion_rmse"], "reference_opinion_rmse": reference_fit["opinion_rmse"],
                "opinion_coverage": fit["opinion_coverage"],
                "reference_opinion_coverage": reference_fit["opinion_coverage"],
            })
    return rows


def per_dataset_row(dataset_index: int, method: str, fit: dict) -> dict:
    """One line of per_dataset.csv; the log-likelihood sd and the input mode are recorded for pmmh only."""
    row = {"dataset": dataset_index, "method": method, "flagged": fit["flagged"], "acceptance": fit["acceptance"],
           "acceptance_warning": bool(acceptance_warning(fit["acceptance"]))}
    for name in QUANTITY_NAMES:
        row |= {f"{name}_{key}": fit["quantities"][name][key] for key in ("mean", "low", "high", "ess", "rhat", "rank")}
    row |= {key: fit[key] for key in ("opinion_rmse", "opinion_coverage", "runtime_s")}
    is_pmmh = method == "pmmh"
    return row | {f"pmmh_{key}": fit[key] if is_pmmh else "" for key in ("loglik_sd", "input_mode")}


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows (dicts with the same keys); an empty list gives an empty file, so no old results stay."""
    with open(path, "w", newline="") as file:
        if rows:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


# ---------------------------------------------------------------------------------------------
# Figures

def draw_intervals(ax, positions: np.ndarray, posteriors: list[dict], colors: list[str], marker: str,
                   label: str | None = None) -> None:
    """Vertical 95% intervals with their posterior means."""
    means, lows, highs = (np.array([posterior[key] for posterior in posteriors]) for key in ("mean", "low", "high"))
    ax.vlines(positions, lows, highs, colors=colors, linewidth=1.6)
    ax.scatter(positions, means, c=colors, marker=marker, s=20, zorder=3, label=label)


def add_legend_room(ax, fraction: float) -> None:
    """Extend the y axis upwards by a fraction of its range, so a legend at the top covers no data."""
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + fraction * (top - bottom))


def plot_intervals(path: Path, name: str, fits: dict, truth: float) -> Path:
    """(1) Each dataset's 95% interval of one quantity, sorted by posterior mean, one panel per method."""
    fig, axes = plt.subplots(1, len(fits), figsize=(4.0 * len(fits) + 0.8, 4.2), sharey=True, squeeze=False)
    for ax, (method, method_fits) in zip(axes[0], fits.items()):
        ordered = sorted(method_fits.values(), key=lambda fit: fit["quantities"][name]["mean"])
        colors = [FLAGGED_COLOR if fit["flagged"] else METHOD_COLORS[method] for fit in ordered]
        draw_intervals(ax, np.arange(len(ordered)), [fit["quantities"][name] for fit in ordered], colors,
                       METHOD_MARKERS[method])
        mark_true_value(ax, truth, axis="y", symbol=QUANTITY_SYMBOLS[name])
        ax.set_xticks([])
        n_flagged = sum(fit["flagged"] for fit in ordered)
        style_axes(ax, f"datasets, sorted by posterior mean ({len(ordered)})",
                   rf"${QUANTITY_SYMBOLS[name]}$" if ax is axes[0, 0] else "",
                   f"{METHODS[method]}\n{n_flagged} of {len(ordered)} flagged (grey)", legend_fontsize=8,
                   legend_location="upper left")
    add_legend_room(axes[0, 0], 0.12)                         # the panels share their y axis
    fig.suptitle(rf"Posterior mean and 95% interval of ${QUANTITY_SYMBOLS[name]}$")
    return save_figure(fig, path)


def plot_coverage(path: Path, summary: dict, levels: list[float]) -> Path:
    """(2) Observed against nominal coverage with Wilson 95% bands, one panel per quantity."""
    methods = [method for method in METHODS if (method, QUANTITY_NAMES[0]) in summary
               and summary[method, QUANTITY_NAMES[0]]["n_used"] > 0]
    fig, axes = plt.subplots(1, len(QUANTITY_NAMES), figsize=(17, 4.4), sharey=True)
    for ax, name in zip(axes, QUANTITY_NAMES):
        ax.plot([0, 1], [0, 1], **TRUE_VALUE_STYLE, label="nominal")
        for method in methods:
            row = summary[method, name]
            observed, lows, highs = (np.array([row[f"coverage_{100 * level:g}{suffix}"] for level in levels])
                                     for suffix in ("", "_wilson_low", "_wilson_high"))
            ax.fill_between(levels, lows, highs, color=METHOD_COLORS[method], alpha=0.10, linewidth=0)
            ax.plot(levels, observed, color=METHOD_COLORS[method], marker=METHOD_MARKERS[method], markersize=6,
                    linewidth=1.6, label=f"{METHODS[method]} ({row['n_used']} fits)")
        ax.set_xlim(min(levels) - 0.05, 1.0)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks(levels)
        style_axes(ax, "nominal level", "observed coverage" if ax is axes[0] else "", rf"${QUANTITY_SYMBOLS[name]}$",
                   legend=ax is axes[0], legend_location="lower right", legend_fontsize=7.5)
    fig.suptitle("Observed against nominal coverage (shaded: Wilson 95% bands; flagged fits excluded)")
    return save_figure(fig, path)


def plot_noise_split(path: Path, fits: dict, true_values: dict) -> Path:
    """(3) Posterior means of σ_p against σ_e per method, with the truth and the curve of constant τ²."""
    fig, axes = plt.subplots(1, len(fits), figsize=(4.0 * len(fits) + 0.8, 5.2), sharex=True, sharey=True, squeeze=False)
    angles = np.linspace(0, np.pi / 2, 200)
    radius = np.sqrt(true_values["total_noise_var"])
    for ax, (method, method_fits) in zip(axes[0], fits.items()):
        means = np.array([[fit["quantities"][name]["mean"] for name in ("process_noise_sd", "expression_noise_sd")]
                          for fit in method_fits.values()])
        colors = [FLAGGED_COLOR if fit["flagged"] else METHOD_COLORS[method] for fit in method_fits.values()]
        ax.plot(radius * np.cos(angles), radius * np.sin(angles), **TRUE_VALUE_STYLE,
                label=r"$\sigma_p^2 + \sigma_e^2 = \tau^2_{\mathrm{true}}$")
        ax.scatter(means[:, 0], means[:, 1], c=colors, marker=METHOD_MARKERS[method], s=26, zorder=3)
        ax.plot(true_values["process_noise_sd"], true_values["expression_noise_sd"], marker="*", markersize=14,
                color="gold", markeredgecolor="black", linestyle="none", zorder=4, label="true values")
        ax.set_aspect("equal")
        style_axes(ax, r"posterior mean of $\sigma_p$", r"posterior mean of $\sigma_e$" if ax is axes[0, 0] else "",
                   METHODS[method], legend=ax is axes[0, 0], legend_fontsize=8, legend_location="lower left")
    fig.suptitle("Split between process and expression noise, one point per dataset (grey: flagged)")
    return save_figure(fig, path)


def plot_ranks(path: Path, fits: dict) -> Path:
    """(4) Histograms of the truth's rank in its posterior, flagged fits excluded (flat if calibrated)."""
    ranks = {method: [fit for fit in method_fits.values() if not fit["flagged"]] for method, method_fits in fits.items()}
    ranks = {method: used_fits for method, used_fits in ranks.items() if used_fits}
    bin_edges = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(len(ranks), len(QUANTITY_NAMES), figsize=(15, 2.5 * len(ranks) + 0.6), sharex=True,
                             sharey="row", squeeze=False)
    for row, (method, used_fits) in enumerate(ranks.items()):
        for ax, name in zip(axes[row], QUANTITY_NAMES):
            ax.hist([fit["quantities"][name]["rank"] for fit in used_fits], bins=bin_edges, color=METHOD_COLORS[method],
                    edgecolor="white", linewidth=1.5)
            ax.axhline(len(used_fits) / (bin_edges.size - 1), **TRUE_VALUE_STYLE)
            style_axes(ax, "rank of the truth" if row == len(ranks) - 1 else "",
                       f"{method}\n({len(used_fits)} fits)" if ax is axes[row, 0] else "",
                       rf"${QUANTITY_SYMBOLS[name]}$" if row == 0 else None, legend=False)
    fig.suptitle("Rank of the true value within each posterior (dotted: uniform)")
    return save_figure(fig, path)


def plot_pmmh_against_kalman(path: Path, fits: dict, kalman_method: str, true_values: dict) -> Path:
    """(5) PMMH's 95% intervals next to those of its matching Kalman method, on the shared datasets."""
    shared = sorted(fits["pmmh"].keys() & fits[kalman_method].keys())
    fig, axes = plt.subplots(1, len(QUANTITY_NAMES), figsize=(19, 4.4))
    for ax, name in zip(axes, QUANTITY_NAMES):
        for method, offset in ((kalman_method, -0.17), ("pmmh", 0.17)):
            posteriors = [fits[method][index]["quantities"][name] for index in shared]
            draw_intervals(ax, np.arange(len(shared)) + offset, posteriors,
                           [METHOD_COLORS[method]] * len(shared), METHOD_MARKERS[method], label=METHODS[method])
        ax.axhline(true_values[name], **TRUE_VALUE_STYLE, label="true value")
        ax.set_xticks(range(len(shared)), [str(index) for index in shared])
        style_axes(ax, "dataset", "", rf"${QUANTITY_SYMBOLS[name]}$", legend=ax is axes[0], legend_fontsize=8,
                   legend_location="upper left")
    add_legend_room(axes[0], 0.3)
    n_flagged = sum(fits["pmmh"][index]["flagged"] for index in shared)
    fig.suptitle("Same posterior, two samplers: posterior mean and 95% interval "
                 f"({n_flagged} of {len(shared)} PMMH fits flagged)")
    return save_figure(fig, path)


def plot_results(output_dir: Path, fits: dict, summary: dict, kalman_method: str, true_values: dict,
                 study: CoverageStudyConfig) -> list[Path]:
    """All figures that the available fits allow; figures of an earlier run are removed first."""
    for old_figure in output_dir.glob("*.png"):
        old_figure.unlink()
    figure_paths = [plot_intervals(output_dir / f"intervals_{name}.png", name, fits, true_values[name])
                    for name in QUANTITY_NAMES]
    figure_paths.append(plot_noise_split(output_dir / "noise_split.png", fits, true_values))
    if any(row["n_used"] for row in summary.values()):
        figure_paths.append(plot_coverage(output_dir / "coverage.png", summary, study.levels))
        figure_paths.append(plot_ranks(output_dir / "truth_ranks.png", fits))
    if fits.get("pmmh", {}).keys() & fits.get(kalman_method, {}).keys():
        figure_paths.append(plot_pmmh_against_kalman(output_dir / "pmmh_vs_kalman.png", fits, kalman_method, true_values))
    return figure_paths


# ---------------------------------------------------------------------------------------------
# Console report

def print_summary(fits: dict, summary: dict, pmmh_rows: list[dict], study: CoverageStudyConfig) -> None:
    percent = f"{100 * INTERVAL_LEVEL:g}"
    header = "".join(f"{QUANTITY_LABELS[name]:>10}" for name in QUANTITY_NAMES)
    for heading, key, number_format in ((f"Coverage of the {percent}% intervals", f"coverage_{percent}", "10.2f"),
                                        ("Mean bias of the posterior mean", "bias", "+10.4f")):
        print(f"\n{heading} (flagged fits excluded)\n  {'method':<10}{'fits':>5}{header}")
        for method in fits:
            cells = "".join(f"{summary[method, name][key]:>{number_format}}" for name in QUANTITY_NAMES)
            print(f"  {method:<10}{summary[method, QUANTITY_NAMES[0]]['n_used']:>5}{cells}")

    print(f"\nFlagged fits (any ESS < {study.min_ess:g} or split R-hat > {study.max_rhat:g}) and total runtime")
    for method, method_fits in fits.items():
        lowest_ess = [min(row["ess"] for row in fit["quantities"].values()) for fit in method_fits.values()]
        highest_rhat = [max(row["rhat"] for row in fit["quantities"].values()) for fit in method_fits.values()]
        print(f"  {method:<10}{sum(fit['flagged'] for fit in method_fits.values()):>3} of {len(method_fits):<3} flagged; "
              f"median over fits of the lowest ESS {np.median(lowest_ess):.0f}, of the highest R-hat "
              f"{np.median(highest_rhat):.3f}; {sum(fit['runtime_s'] for fit in method_fits.values()) / 60:.1f} min")

    print(f"\nAcceptance rate after burn-in (outside {ACCEPTANCE_RANGE[0]:.0%}-{ACCEPTANCE_RANGE[1]:.0%} is a warning only)")
    for method, method_fits in fits.items():
        rates = {dataset_index: fit["acceptance"] for dataset_index, fit in method_fits.items()}
        warned = [f"{dataset_index:02d}: {rate:.2f}" for dataset_index, rate in rates.items() if acceptance_warning(rate)]
        print(f"  {method:<10}median {np.median(list(rates.values())):.2f}, range {min(rates.values()):.2f}-"
              f"{max(rates.values()):.2f}" + (f"; warning for dataset(s) {', '.join(warned)}" if warned else ""))

    if pmmh_rows:
        print(f"\nPMMH minus {pmmh_rows[0]['reference']}: z = difference of posterior means / Monte Carlo s.e. "
              f"(* = a fit is flagged)\n  {'dataset':<10}{header}")
        for dataset_index in sorted({row["dataset"] for row in pmmh_rows}):
            rows = [row for row in pmmh_rows if row["dataset"] == dataset_index]
            mark = " *" if rows[0]["flagged"] or rows[0]["reference_flagged"] else ""
            print(f"  {dataset_index:<10}" + "".join(f"{row['z']:>+10.1f}" for row in rows) + mark)
        print(f"  |z| < 2 in {np.mean([abs(row['z']) < 2 for row in pmmh_rows]):.0%} of {len(pmmh_rows)} comparisons")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Coverage study over repeated datasets (plan 1.3).")
    parser.add_argument("--quick", action="store_true", help="small run to test the script, written to a quick/ subfolder")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel processes")
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS), help="methods to run now")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    config = load_base_config()
    inference_config = load_inference_config(INFERENCE_CONFIG_PATH)
    study = load_study_config(STUDY_CONFIG_PATH)
    output_dir = OUTPUT_DIR
    if arguments.quick:
        output_dir = OUTPUT_DIR / "quick"
        study = replace(study, n_datasets=QUICK_DATASETS, n_joint=QUICK_JOINT, n_pmmh=QUICK_PMMH,
                        min_ess=QUICK_MIN_ESS, max_rhat=QUICK_MAX_RHAT, mcmc_overrides={})
        inference_config = replace(inference_config, mcmc=replace(
            inference_config.mcmc, n_iterations=QUICK_ITERATIONS, burn_in=QUICK_BURN_IN))
    kalman_method = matching_kalman_method(inference_config)
    fits_dir = output_dir / "fits"
    fits_dir.mkdir(parents=True, exist_ok=True)

    all_chains = planned_chains(study, fits_dir)
    check_existing_fits(all_chains, inference_config, study)
    for config_path in (BASE_CONFIG_PATH, INFERENCE_CONFIG_PATH, STUDY_CONFIG_PATH):
        shutil.copyfile(config_path, output_dir / config_path.name)

    print(describe_dataset(config))
    print(f"Study: {study.n_datasets} datasets, {study.n_joint} joint, {study.n_pmmh} PMMH; "
          f"parameterization {study.parameterization}; {inference_config.mcmc}, overrides {study.mcmc_overrides}; "
          f"{inference_config.pmmh} (matches {kalman_method})")
    if arguments.quick:
        print(f"Quick run: these sizes, no mcmc_overrides, and looser flags (ESS < {study.min_ess}, R-hat > {study.max_rhat}), "
              "replace those in the copied configs")
    datasets = simulate_datasets(config, study)
    run_missing_chains(planned_chains(study, fits_dir, tuple(arguments.methods)), config, datasets, inference_config,
                       study, arguments.workers)

    true_values = true_quantities(config)
    fits = load_fits(all_chains, datasets, true_values, study)
    n_ignored = len(set(fits_dir.glob("*.npz")) - {task.path for task in all_chains})
    if n_ignored:
        print(f"  {n_ignored} fit file(s) outside the current study design ignored")
    summary = {(method, name): summarise_method(fits[method], name, true_values[name], study)
               for method in fits for name in QUANTITY_NAMES}
    approximation_rows = [row for method in KALMAN_INPUT_MODES
                          for row in paired_rows("approximation", method, "joint", fits)]
    pmmh_rows = paired_rows("sampler", "pmmh", kalman_method, fits)

    write_csv(output_dir / "summary.csv", [{"method": method, "quantity": name, **row}
                                           for (method, name), row in summary.items()])
    write_csv(output_dir / "per_dataset.csv", [per_dataset_row(dataset_index, method, fit)
                                               for method in fits for dataset_index, fit in fits[method].items()])
    write_csv(output_dir / "paired.csv", approximation_rows + pmmh_rows)
    figure_paths = plot_results(output_dir, fits, summary, kalman_method, true_values, study)

    print_summary(fits, summary, pmmh_rows, study)
    print(f"\nWritten to {output_dir.relative_to(REPO_ROOT)}: summary.csv, per_dataset.csv, paired.csv, "
          + ", ".join(path.name for path in figure_paths))


if __name__ == "__main__":
    main()
