"""Transition counts and explicitly approximate small-step generator estimates."""

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from .validation import positive_int


def transition_counts(states, n_states):
    n_states = positive_int(n_states, "n_states")
    states = np.asarray(states)
    if states.ndim != 1 or len(states) < 2 or states.dtype.kind not in "iu":
        raise ValueError("states must be an integer vector of length >= 2")
    if np.any(states < 0) or np.any(states >= n_states):
        raise ValueError("state index outside [0, n_states)")
    counts = np.zeros((n_states, n_states), dtype=np.int64)
    np.add.at(counts, (states[:-1], states[1:]), 1)
    return counts


def empirical_transition(states, n_states):
    counts = transition_counts(states, n_states)
    totals = counts.sum(axis=1, keepdims=True)
    probabilities = np.divide(counts, totals, out=np.full(counts.shape, np.nan), where=totals > 0)
    return probabilities, counts


def small_step_generator(states, n_states, *, sample_step):
    if not np.isfinite(sample_step) or sample_step <= 0:
        raise ValueError("sample_step must be positive")
    counts = transition_counts(states, n_states).astype(float)
    exposure = counts.sum(axis=1) * sample_step
    if np.any(exposure == 0):
        raise ValueError("generator is unidentified for states with no observed exposure")
    np.fill_diagonal(counts, 0)
    generator = counts / exposure[:, None]
    np.fill_diagonal(generator, -generator.sum(axis=1))
    return generator, counts, exposure


def fit_generator(transition, initial, *, sample_step, max_iterations=300):
    """Least-squares expm fit, not proof of Markovianity or embeddability."""
    p, q = np.asarray(transition, float), np.asarray(initial, float)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or p.shape != q.shape or not p.size:
        raise ValueError("transition and initial must be nonempty square matrices of equal shape")
    if not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("transition must be finite and row-stochastic")
    mask = ~np.eye(len(p), dtype=bool)
    if not np.isfinite(q).all() or np.any(q[mask] < 0) or not np.allclose(q.sum(axis=1), 0):
        raise ValueError("initial must be a valid generator")
    if not np.isfinite(sample_step) or sample_step <= 0:
        raise ValueError("sample_step must be positive")
    positive_int(max_iterations, "max_iterations")
    if len(p) == 1:
        return np.zeros((1, 1))

    def unpack(rates):
        result = np.zeros_like(q)
        result[mask] = rates
        np.fill_diagonal(result, -result.sum(axis=1))
        return result

    result = minimize(
        lambda rates: np.sum((expm(sample_step * unpack(rates)) - p) ** 2),
        q[mask],
        bounds=[(0, None)] * mask.sum(),
        method="L-BFGS-B",
        options={"maxiter": max_iterations},
    )
    if not result.success:
        raise RuntimeError(f"generator fit failed: {result.message}")
    return unpack(result.x)
