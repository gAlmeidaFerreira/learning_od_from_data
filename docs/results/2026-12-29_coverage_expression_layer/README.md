# Coverage study: separating process noise from expression noise

The study tests whether the parameters of the DeGroot model with an expression layer can be recovered from noisy labels. In particular, it tests whether process noise σ_p can be told apart from expression noise σ_e. It simulates 50 datasets with known parameters on one network, computes the posterior for each, and counts how often the credible intervals contain the true values.

Conclusions are in [docs/PROJECT_PLAN.md](../../PROJECT_PLAN.md), section 1.3.

## Run

- **Date:** 2026-12-29
- **Code:** commit `e394d4d`. The run was made shortly before this commit, with the same study code and configs.
- **Command**, from the repository root:

  ```
  python -m checks.check_coverage --methods kalman_fv kalman_f joint --workers 8
  ```

| Method | Likelihood | Datasets | Chains per dataset |
| --- | --- | --- | --- |
| `kalman_fv` | Per-agent Kalman filter, `filtered_var` neighbour inputs | 50 | 2 |
| `kalman_f` | Per-agent Kalman filter, `filtered` neighbour inputs | 50 | 2 |
| `joint` | Joint Kalman filter (exact model) | First 20 of the 50 | 1 |

All three use exact Metropolis–Hastings. The study's fourth method, correlated PMMH (`pmmh`), was not run.

## Quantities

| Name in the files | Symbol | Meaning |
| --- | --- | --- |
| `self_weight` | λ | Weight an agent keeps on its own previous opinion |
| `process_noise_sd` | σ_p | Noise on each opinion update |
| `expression_noise_sd` | σ_e | Deviation of an expression from the hidden opinion |
| `total_noise_var` | τ² = σ_p² + σ_e² | Total noise variance |
| `expression_share` | f = σ_e² / τ² | Share of the total noise that comes from expression |

## Files

**Tables**

- `summary.csv`: one row per method and quantity. Coverage of the 50%, 80% and 95% intervals with Wilson 95% bands, bias, RMSE, mean interval width, and accuracy of the hidden opinions.
- `per_dataset.csv`: one row per dataset and method. Posterior mean, 95% interval, effective sample size (ESS), split R-hat and rank of the true value for each quantity; convergence flag, acceptance rate, hidden-opinion accuracy and runtime. The `pmmh_` columns are empty.
- `paired.csv`: one row per dataset, per-agent method and quantity. Differences between each per-agent method and `joint` on the 20 shared datasets.

**Figures**

- `intervals_<quantity>.png` (five files): 95% interval of every dataset, sorted by posterior mean, one panel per method.
- `coverage.png`: observed against nominal coverage.
- `noise_split.png`: posterior means of σ_p against σ_e, with the curve of constant total noise.
- `truth_ranks.png`: histograms of the rank of the true value within each posterior.

**Configs**, copied when the run started

- `degroot_base.yaml`: true parameters, network and simulation settings.
- `inference_base.yaml`: priors and sampler settings.
- `coverage_study.yaml`: study design, chain starts, sampler coordinates and convergence thresholds.
