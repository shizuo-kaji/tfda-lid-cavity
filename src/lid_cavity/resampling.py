"""Block randomization and multiple-testing utilities with explicit null assumptions."""

import itertools

import numpy as np

from .validation import positive_int


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("p values must be a finite vector in [0, 1]")
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def shuffle_blocks(values, block_size, rng, *, minimum_blocks=4):
    """Permute blocks of retained source observations, restoring the missing mask.

    Block size counts valid observations under the requested skip convention.
    Within-block order in that retained sequence survives, not all physical-time
    correlations. Null: exchangeability of those blocks conditional on the mask.
    """
    positive_int(block_size, "block_size")
    x = np.asarray(values)
    positions = np.flatnonzero(x >= 0)
    retained = x[positions].copy()
    n_blocks = len(retained) // block_size
    if n_blocks < minimum_blocks:
        raise ValueError(f"need {minimum_blocks} retained-observation blocks; found {n_blocks}")
    blocks = retained[: n_blocks * block_size].reshape(n_blocks, block_size)
    retained[: n_blocks * block_size] = blocks[rng.permutation(n_blocks)].reshape(-1)
    result = x.copy()
    result[positions] = retained
    return result, n_blocks


def exact_block_permutations(values, block_size, *, minimum_blocks=4, max_blocks=5):
    """Enumerate all n_blocks! retained-observation permutations when n_blocks <= max_blocks.

    Supports both non-negative integer-coded arrays (missing < 0) and floating-point
    arrays (missing is non-finite). Returns (list_of_permuted_arrays, n_blocks).
    """
    positive_int(block_size, "block_size")
    positive_int(max_blocks, "max_blocks")
    x = np.asarray(values)
    if np.issubdtype(x.dtype, np.floating):
        positions = np.flatnonzero(np.isfinite(x))
    else:
        positions = np.flatnonzero(x >= 0)
    retained = x[positions].copy()
    n_blocks = len(retained) // block_size
    if n_blocks < minimum_blocks:
        raise ValueError(f"need {minimum_blocks} retained-observation blocks; found {n_blocks}")
    if n_blocks > max_blocks:
        raise ValueError(
            f"n_blocks={n_blocks} exceeds max_blocks={max_blocks} for exact enumeration"
        )
    head = retained[: n_blocks * block_size].reshape(n_blocks, block_size)
    outputs = []
    for perm in itertools.permutations(range(n_blocks)):
        permuted = retained.copy()
        permuted[: n_blocks * block_size] = head[list(perm)].reshape(-1)
        out = x.copy()
        out[positions] = permuted
        outputs.append(out)
    return outputs, n_blocks


def monte_carlo_p(observed, null, *, tol=1e-12):
    null = np.asarray(null, float)
    if not len(null) or not np.isfinite(null).all() or not np.isfinite(observed):
        raise ValueError("finite observed and nonempty null statistics required")
    return float((1 + np.count_nonzero(null >= observed - tol)) / (len(null) + 1))


def exact_permutation_p(observed, all_permutation_stats, *, tol=1e-12):
    """Uniform exact permutation p-value across all m! distinct block permutations."""
    stats = np.asarray(all_permutation_stats, float)
    if not len(stats) or not np.isfinite(stats).all() or not np.isfinite(observed):
        raise ValueError("finite observed and nonempty permutation statistics required")
    return float(np.mean(stats >= observed - tol))
