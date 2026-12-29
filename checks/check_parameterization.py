# Does sampling in "noise_split" coordinates (logit λ, log τ², logit f) mix better than in "natural"
# ones (logit λ, log σ_p, log σ_e), and give the same posterior? Exact MH on the per-agent Kalman
# likelihood ("filtered_var" inputs) on the baseline dataset of notebook 02, two chains per
# parameterization from the coverage study's starts (report only, no assertions).
#
# Run from the repository root:  python -m checks.check_parameterization

import os

# One BLAS thread per process: the chains run in parallel processes (see check_pmmh.py).
for blas_thread_variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(blas_thread_variable, "1")

import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from checks.check_coverage import STUDY_CONFIG_PATH, load_study_config
from checks.common import (
    BASE_CONFIG_PATH,
    CHECK_RESULTS_DIR,
    INFERENCE_CONFIG_PATH,
    QUANTITY_LABELS,
    REPO_ROOT,
    acceptance_warning,
    derived_quantities,
    describe_dataset,
    load_base_config,
    monte_carlo_z,
    summarise_posterior,
)
from checks.plotting import dataset_title, save_figure, style_axes
from src import kalman, simulate
from src.config import Config
from src.inference import (
    PARAMETERIZATIONS,
    InferenceConfig,
    Parameterization,
    autocorrelation,
    load_inference_config,
    pseudo_marginal_mh,
    to_unconstrained,
)

OUTPUT_DIR = CHECK_RESULTS_DIR / "parameterization"
INPUT_MODE = "filtered_var"
COLORS = {"natural": "#257de0", "noise_split": "#f47230"}
LINE_STYLES = {"natural": "-", "noise_split": "--"}
SHOWN_LAGS = 200


def run_chain(task: tuple[Parameterization, dict, Config, dict, InferenceConfig, np.random.SeedSequence]) -> dict:
    """One exact-MH chain in the given parameterization from the given start (natural scale)."""
    parameterization, start, config, dataset, inference_config, seed_sequence = task
    return pseudo_marginal_mh(
        lambda params, noise: kalman.per_agent_kalman_loglik(
            dataset["y"], dataset["W"], params, config.simulation, input_mode=INPUT_MODE),
        to_unconstrained(replace(config.model, **start), parameterization), config.model, inference_config.priors,
        inference_config.mcmc, np.random.default_rng(seed_sequence), parameterization=parameterization)


def print_report(summaries: dict, minutes: dict) -> None:
    """Posterior means, intervals and z side by side, then ESS and ESS per minute."""
    natural, split = summaries["natural"], summaries["noise_split"]
    print("\nPosterior mean [95% interval]; z = difference of means / combined Monte Carlo s.e.")
    for name, label in QUANTITY_LABELS.items():
        cells = [f"{row['mean']:.4f} [{row['low']:.4f}, {row['high']:.4f}]" for row in (natural[name], split[name])]
        print(f"  {label:<4} natural {cells[0]}   noise_split {cells[1]}   "
              f"z = {monte_carlo_z(split[name], natural[name]):+.1f}")
    print(f"\n  {'':<4} {'ESS natural':>12} {'noise_split':>12} {'ratio':>6} {'ESS/min natural':>16} {'noise_split':>12} "
          f"{'R-hat natural':>14} {'noise_split':>12}")
    for name, label in QUANTITY_LABELS.items():
        natural_ess, split_ess = natural[name]["ess"], split[name]["ess"]
        print(f"  {label:<4} {natural_ess:>12.0f} {split_ess:>12.0f} {split_ess / natural_ess:>6.2f} "
              f"{natural_ess / minutes['natural']:>16.0f} {split_ess / minutes['noise_split']:>12.0f} "
              f"{natural[name]['rhat']:>14.3f} {split[name]['rhat']:>12.3f}")


def plot_mixing(path: Path, kept_params: dict, title: str) -> Path:
    """The posterior in both coordinate systems, and the autocorrelation of f in each chain."""
    draws = derived_quantities(np.concatenate(kept_params["noise_split"]))
    process_sd, expression_sd, total_noise_var, expression_share = draws[:, 1:].T
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    scatter_style = {"s": 3, "alpha": 0.25, "color": "0.35"}
    axes[0].scatter(np.log(process_sd), np.log(expression_sd), **scatter_style)
    style_axes(axes[0], r"$\log \sigma_p$", r"$\log \sigma_e$", '"natural" coordinates', legend=False)
    axes[1].scatter(np.log(total_noise_var), np.log(expression_share / (1 - expression_share)), **scatter_style)
    style_axes(axes[1], r"$\log \tau^2$", r"$\mathrm{logit}\, f$", '"noise_split" coordinates', legend=False)
    for parameterization, chains in kept_params.items():
        for chain, params in enumerate(chains):
            axes[2].plot(autocorrelation(derived_quantities(params)[:, -1])[:SHOWN_LAGS],
                         color=COLORS[parameterization], linestyle=LINE_STYLES[parameterization], linewidth=1.6,
                         label=parameterization if chain == 0 else None)
    axes[2].axhline(0, color="0.6", linewidth=0.8)
    style_axes(axes[2], "lag", "autocorrelation", r"Mixing of $f$, one line per chain")
    fig.suptitle("Same posterior in two coordinate systems " + title)
    return save_figure(fig, path)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_base_config()
    inference_config = load_inference_config(INFERENCE_CONFIG_PATH)
    starts = load_study_config(STUDY_CONFIG_PATH).starts[:2]
    for config_path in (BASE_CONFIG_PATH, INFERENCE_CONFIG_PATH, STUDY_CONFIG_PATH):
        shutil.copyfile(config_path, OUTPUT_DIR / config_path.name)

    full_dataset = simulate.simulate(config)
    dataset = {"y": full_dataset["y"], "W": full_dataset["W"]}      # only what the workers need
    print(describe_dataset(config))
    print(f"Exact MH, per-agent Kalman ({INPUT_MODE}), {len(starts)} chains each; {inference_config.mcmc}")

    settings = [(parameterization, start) for parameterization in PARAMETERIZATIONS for start in starts]
    chain_seeds = np.random.SeedSequence(inference_config.seed).spawn(len(settings))
    tasks = [(*setting, config, dataset, inference_config, seed) for setting, seed in zip(settings, chain_seeds)]
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        results = list(pool.map(run_chain, tasks))

    burn_in = inference_config.mcmc.burn_in
    kept_params, summaries, minutes = {}, {}, {}
    for parameterization in PARAMETERIZATIONS:
        chains = [result for result in results if result["parameterization"] == parameterization]
        kept_params[parameterization] = [chain["params"][burn_in:] for chain in chains]
        summaries[parameterization] = summarise_posterior(kept_params[parameterization])
        minutes[parameterization] = sum(chain["runtime_s"] for chain in chains) / 60
        chain_rates = [chain["accepted"][burn_in:].mean() for chain in chains]
        acceptance = float(np.mean(chain_rates))
        print(f"  {parameterization:<12} acceptance {acceptance:.2f}{acceptance_warning(acceptance)} "
              f"(per chain {', '.join(f'{rate:.2f}' for rate in chain_rates)}); {60 * minutes[parameterization]:.0f} s over both chains")
    print_report(summaries, minutes)
    figure_path = plot_mixing(OUTPUT_DIR / "mixing.png", kept_params, dataset_title(config))
    print(f"\nFigure: {figure_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
