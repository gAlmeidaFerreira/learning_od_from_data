# Tests of the Kalman likelihoods: against the expression-layer code of tag v0.1.0, which reduces to
# the one-layer model when its expression noise is 0, and against the brute-force joint Gaussian.
#
# Run from the repository root:  python -m unittest tests.test_kalman

import unittest
from pathlib import Path

import numpy as np

from src.config import ModelParams, NetworkConfig, SimulationConfig
from src.kalman import brute_force_loglik, kalman_loglik, per_agent_kalman_loglik
from src.model import build_network
from src.neighbour_inputs import INPUT_MODES
from src.observation import observe

# Made with the code of tag v0.1.0 at expression_noise_sd = 0, measurement_noise_sd = 0.1 and the other
# values below: one dataset (y, W; n = 50, T = 100, seed 42) and its log-likelihoods.
REFERENCE_PATH = Path(__file__).parent / "fixtures" / "v0_1_0_without_expression_noise.npz"
MODEL_PARAMS = ModelParams(dynamics="degroot", self_weight=0.3, process_noise_sd=0.05, score_noise_sd=0.1,
                           observation="continuous")
SIMULATION = SimulationConfig(T=100, x0_mean=0.5, x0_sd=0.2)
REGRESSION_TOLERANCE = 1e-6
BRUTE_FORCE_TOLERANCE = 1e-8


class RegressionAgainstExpressionLayerCodeTest(unittest.TestCase):
    def setUp(self):
        with np.load(REFERENCE_PATH) as saved:
            self.reference = dict(saved)

    def assert_matches_reference(self, name: str, value: float):
        self.assertAlmostEqual(value, float(self.reference[f"loglik_{name}"]), delta=REGRESSION_TOLERANCE)

    def test_joint_kalman(self):
        value = kalman_loglik(self.reference["y"], self.reference["W"], MODEL_PARAMS, SIMULATION)
        self.assert_matches_reference("joint", value)

    def test_per_agent_kalman(self):
        for input_mode in INPUT_MODES:
            with self.subTest(input_mode=input_mode):
                value = per_agent_kalman_loglik(self.reference["y"], self.reference["W"], MODEL_PARAMS, SIMULATION,
                                                input_mode=input_mode)
                self.assert_matches_reference(input_mode, value)


class BruteForceTest(unittest.TestCase):
    def test_joint_kalman_matches_brute_force(self):
        """n = 3, T = 5, with and without missing posts; any y will do, so x is not simulated."""
        rng = np.random.default_rng(0)
        _, W = build_network(NetworkConfig(type="watts_strogatz", n_agents=3, k=2, p=0.0), rng)
        all_scores = observe(rng.normal(SIMULATION.x0_mean, SIMULATION.x0_sd, size=(5, 3)), MODEL_PARAMS, rng)
        scores_with_gaps = all_scores.copy()
        scores_with_gaps[1, 0] = np.nan      # one missing post
        scores_with_gaps[3, :] = np.nan      # a time step with no posts
        for label, y in {"all posts": all_scores, "with gaps": scores_with_gaps}.items():
            with self.subTest(label):
                self.assertAlmostEqual(kalman_loglik(y, W, MODEL_PARAMS, SIMULATION),
                                       brute_force_loglik(y, W, MODEL_PARAMS, SIMULATION), delta=BRUTE_FORCE_TOLERANCE)


if __name__ == "__main__":
    unittest.main()
