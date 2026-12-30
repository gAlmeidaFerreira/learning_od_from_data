# Neighbour inputs of the per-agent filters (plan 1.2). Agent i's filter tracks only x_i, so the
# neighbours' opinions x_{j,t-1} in its update are replaced by an input chosen with input_mode:
#   "observed":     their raw scores Y_{j,t-1} (plug-in; biased, since Y carries an error the
#                   neighbours never saw)
#   "filtered":     their filtered means m_{j,t-1}, computed by the neighbours' own filters in the
#                   same pass (only data up to t-1) and taken as exact
#   "filtered_var": m_{j,t-1} with its variance P_{j,t-1} (default)
# Shared by the per-agent Kalman and particle filters.

from typing import Literal

import numpy as np

InputMode = Literal["observed", "filtered", "filtered_var"]
INPUT_MODES: tuple[InputMode, ...] = ("observed", "filtered", "filtered_var")


def validate_per_agent_inputs(y: np.ndarray, input_mode: str) -> None:
    """Raise if input_mode is unknown or y has missing posts (not supported by the per-agent filters yet)."""
    if input_mode not in INPUT_MODES:
        raise ValueError(f"Unsupported input_mode: {input_mode!r} (expected one of {INPUT_MODES})")
    if np.isnan(y).any():
        raise NotImplementedError("missing posts are not supported by the per-agent filter yet")


def neighbour_input(
    input_mode: InputMode, y_t: np.ndarray, opinion_mean: np.ndarray, opinion_var: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of the opinions the neighbours read at t + 1, each of shape (n,).

    opinion_mean and opinion_var are the filtered m_t and P_t; the variance is 0 in the modes that
    take their input as exact.
    """
    input_mean = y_t if input_mode == "observed" else opinion_mean
    input_var = opinion_var if input_mode == "filtered_var" else np.zeros_like(opinion_var)
    return input_mean, input_var
