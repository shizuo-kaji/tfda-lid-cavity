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


def jump_chain_memory(states, *, error_policy="skip"):
    """Compare order-1 vs. order-2 conditional entropies of the topological jump chain.

    Returns H1 = H(X_{n+1} | X_n), H2 = H(X_{n+1} | X_n, X_{n-1}), and the non-Markovian
    topological phase memory gain I(X_{n+1}; X_{n-1} | X_n) = H1 - H2 >= 0 in bits.
    """
    import math
    from collections import Counter

    import pandas as pd

    if error_policy not in {"skip", "break"}:
        raise ValueError("error_policy must be 'skip' or 'break'")
    arr = np.asarray(states, dtype=object)
    # Extract contiguous jump-chain segments respecting error_policy
    segments: list[list[object]] = []
    cur: list[object] = []
    for val in arr:
        is_missing = pd.isna(val) or (isinstance(val, (int, np.integer)) and int(val) < 0)
        if is_missing:
            if error_policy == "break" and cur:
                segments.append(cur)
                cur = []
            continue
        if not cur or cur[-1] != val:
            cur.append(val)
    if cur:
        segments.append(cur)

    pairs = [(seg[i], seg[i + 1]) for seg in segments for i in range(len(seg) - 1)]
    triples = [(seg[i], seg[i + 1], seg[i + 2]) for seg in segments for i in range(len(seg) - 2)]
    if not pairs:
        return {
            "jump_steps": 0,
            "triples": 0,
            "h1_bits": None,
            "h2_bits": None,
            "memory_gain_bits": None,
        }

    pair_counts = Counter(pairs)
    src_counts = Counter(u for u, _ in pairs)
    n_pairs = len(pairs)
    h1 = math.fsum(
        -(c / n_pairs) * float(np.log2(c / src_counts[u]))
        for (u, _), c in sorted(pair_counts.items())
    )

    if not triples:
        return {
            "jump_steps": n_pairs,
            "triples": 0,
            "h1_bits": float(h1),
            "h2_bits": None,
            "memory_gain_bits": None,
        }

    # Evaluate H1_matched and H2 on the exact same set of length-3 jump triples (X_{n-1}, X_n, X_{n+1})
    tri_counts = Counter(triples)
    hist2_counts = Counter((w, u) for w, u, _ in triples)
    mid_counts = Counter(u for _, u, _ in triples)
    mid_next_counts = Counter((u, v) for _, u, v in triples)
    n_tri = len(triples)
    h1_tri = math.fsum(
        -(c / n_tri) * float(np.log2(c / mid_counts[u]))
        for (u, _), c in sorted(mid_next_counts.items())
    )
    h2 = math.fsum(
        -(c / n_tri) * float(np.log2(c / hist2_counts[(w, u)]))
        for (w, u, _), c in sorted(tri_counts.items())
    )
    return {
        "jump_steps": n_pairs,
        "triples": n_tri,
        "h1_bits": float(max(0.0, h1)),
        "h1_matched_bits": float(max(0.0, h1_tri)),
        "h2_bits": float(max(0.0, h2)),
        "memory_gain_bits": float(max(0.0, h1_tri - h2)),
    }
