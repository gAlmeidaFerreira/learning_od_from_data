# Unit tests of the sampler's parameter transforms.
#
# Run from the repository root:  python -m unittest tests.test_inference

import unittest

import numpy as np

from src.config import ModelParams
from src.inference import (
    PARAMETER_NAMES,
    PARAMETERIZATIONS,
    Parameterization,
    from_unconstrained,
    log_jacobian,
    to_unconstrained,
)

MODEL_PARAMS = ModelParams(dynamics="degroot", self_weight=0.3, process_noise_sd=0.05, expression_noise_sd=0.05,
                           measurement_noise_sd=0.1, observation="continuous")
N_RANDOM_POINTS = 10
FINITE_DIFFERENCE_STEP = 1e-5


def random_thetas(parameterization: Parameterization) -> np.ndarray:
    """Points spread around the true parameters, wide enough to reach unequal noise splits."""
    rng = np.random.default_rng(0)
    return to_unconstrained(MODEL_PARAMS, parameterization) + rng.normal(scale=1.5, size=(N_RANDOM_POINTS, 3))


def natural_scale(theta: np.ndarray, parameterization: Parameterization) -> np.ndarray:
    """(λ, σ_p, σ_e) at θ."""
    params = from_unconstrained(theta, MODEL_PARAMS, parameterization)
    return np.array([getattr(params, name) for name in PARAMETER_NAMES])


class ParameterTransformTest(unittest.TestCase):
    def test_log_jacobian_matches_finite_differences(self):
        for parameterization in PARAMETERIZATIONS:
            for theta in random_thetas(parameterization):
                with self.subTest(parameterization=parameterization, theta=theta):
                    jacobian = np.column_stack([
                        (natural_scale(theta + step, parameterization) - natural_scale(theta - step, parameterization))
                        / (2 * FINITE_DIFFERENCE_STEP)
                        for step in FINITE_DIFFERENCE_STEP * np.eye(theta.size)])
                    numerical = np.linalg.slogdet(jacobian).logabsdet
                    self.assertAlmostEqual(log_jacobian(theta, parameterization), numerical, places=7)

    def test_round_trip(self):
        for parameterization in PARAMETERIZATIONS:
            for theta in random_thetas(parameterization):
                with self.subTest(parameterization=parameterization, theta=theta):
                    params = from_unconstrained(theta, MODEL_PARAMS, parameterization)
                    np.testing.assert_allclose(to_unconstrained(params, parameterization), theta, atol=1e-10)

    def test_unknown_parameterization_is_rejected(self):
        with self.assertRaises(ValueError):
            to_unconstrained(MODEL_PARAMS, "unknown")  # type: ignore[arg-type]  # invalid on purpose


if __name__ == "__main__":
    unittest.main()
