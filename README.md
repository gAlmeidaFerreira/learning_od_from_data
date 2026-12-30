Learning the parameters of opinion-dynamics models from noisy observations, using a hidden-state model whose likelihood is computed with a Kalman filter or estimated with a particle filter.

The hidden state is the opinion `x` expressed in each text. Neighbours react to `x`; researchers see only a noisy score `Y = x + e` of the text. An earlier version with a separate expression layer is kept as tag `v0.1.0`.

```
learning_od_from_data/
├── README.md                          # Project goal and file overview.
├── requirements.txt                   # Python dependencies.
├── .gitignore                         # Files and folders excluded from git.
├── docs/
│   ├── PROJECT_PLAN.md                # Project plan: phases, conventions, decisions and open questions.
│   └── results/                       # Saved results of finished studies.
├── configs/
│   ├── degroot_base.yaml              # Parameters for the baseline DeGroot simulation.
│   ├── inference_base.yaml            # Priors, MCMC and PMMH settings.
│   └── coverage_study.yaml            # Design of the coverage study.
├── src/
│   ├── __init__.py                    # Marks src as a Python package.
│   ├── config.py                      # Loads YAML config files into parameter dataclasses.
│   ├── model.py                       # Network and opinion dynamics.
│   ├── observation.py                 # Observation layer: noisy scores Y of the texts and their likelihood.
│   ├── neighbour_inputs.py            # Neighbour-input modes shared by the per-agent filters.
│   ├── simulate.py                    # Generates ground-truth hidden opinions and their noisy scores.
│   ├── kalman.py                      # Exact Kalman-filter likelihood (joint and per-agent), the reference for the particle filter.
│   ├── particle_filter.py             # Particle-filter estimate of the log-likelihood (joint and per-agent).
│   ├── inference.py                   # Exact MH and correlated PMMH for (λ, σ_p, σ_o).
│   └── states.py                      # Hidden opinions with parameter uncertainty integrated out.
├── checks/
│   ├── common.py                      # Shared helpers: paths, base config, λ profiles, profile width.
│   ├── plotting.py                    # Shared figure helpers: style, λ-profile figure, log ticks, saving.
│   ├── check_joint_filter.py          # Joint particle filter vs. the exact joint Kalman likelihood.
│   ├── check_per_agent_filter.py      # Per-agent particle filter vs. the per-agent Kalman filter.
│   ├── check_plugin_bias.py           # Bias from plug-in neighbour inputs (per-agent vs. joint Kalman).
│   ├── check_correlated_pf.py         # Noise-driven filter: unbiasedness, smoothness, correlation payoff.
│   ├── check_pmmh.py                  # PMMH posteriors vs. exact MH on the Kalman likelihoods.
│   ├── check_states.py                # Hidden-opinion estimates: accumulator vs. re-run filter, RMSE and coverage.
│   ├── check_parameterization.py      # Mixing of the two sampler parameterizations.
│   └── check_coverage.py              # Coverage study over repeated datasets.
├── tests/
│   ├── fixtures/                      # Reference values from the code of tag v0.1.0.
│   ├── test_inference.py              # Parameter transforms of the sampler.
│   └── test_kalman.py                 # Kalman likelihoods vs. v0.1.0 and vs. brute force.
├── notebooks/
│   ├── 01_sanity_checks.ipynb         # Sanity checks of the model, simulator and Kalman filter.
│   └── 02_simulate_and_filter.ipynb   # The method so far: data, filtering, likelihood, plug-in bias, posteriors.
└── results/                           # Generated figures and configs (git-ignored); checks write to results/checks/<name>/.
```
