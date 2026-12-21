"""Nearest-neighbour conditional information, with explicit temporal exclusion.

Frenzel--Pompe/KSG-1: psi(k) + mean(psi(n_z+1)-psi(n_xz+1)-psi(n_yz+1)).
Counts use the strict joint kth-neighbour radius in the maximum norm, excluding
self and observations within the declared temporal radius in ALL spaces.
Estimates may be negative at finite sample size; never clip them to zero.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

from .validation import positive_int, time_axis


def conditional_information(x, y, z, *, neighbors=8, anchors=None, exclusion=0):
    """Return conditional mutual information in bits on complete finite tuples.

    Scaling and any tie-breaking noise belong to the caller's prespecified
    preprocessing. Anchors are ORIGINAL sample indices, not compressed time.
    """
    positive_int(neighbors, "neighbors")
    if isinstance(exclusion, bool) or not isinstance(exclusion, (int, np.integer)) or exclusion < 0:
        raise ValueError("exclusion must be a nonnegative integer")
    arrays = [np.asarray(a, dtype=float) for a in (x, y, z)]
    arrays = [a[:, None] if a.ndim == 1 else a for a in arrays]
    n = len(arrays[0])
    if any(a.ndim != 2 or len(a) != n or not np.isfinite(a).all() for a in arrays):
        raise ValueError("complete finite equally sized one/two-dimensional arrays required")
    if not n or any(a.shape[1] == 0 for a in arrays):
        raise ValueError("nonempty variables required")
    anchors = (
        np.arange(n, dtype=np.float64) if anchors is None else np.asarray(anchors, dtype=np.float64)
    )
    if anchors.shape != (n,) or not np.isfinite(anchors).all() or np.any(np.diff(anchors) <= 0):
        raise ValueError("strictly increasing original anchors required")
    left = np.searchsorted(anchors, anchors - exclusion, side="left")
    right = np.searchsorted(anchors, anchors + exclusion, side="right")
    max_excluded = int((right - left).max())
    if n - max_excluded < neighbors:
        raise ValueError("insufficient neighbours outside temporal exclusion")
    x, y, z = arrays
    joint = np.column_stack([x, y, z])
    distances, indices = cKDTree(joint).query(joint, k=neighbors + max_excluded, p=np.inf)
    distances[np.abs(anchors[indices] - anchors[:, None]) <= exclusion] = np.inf
    radius = np.partition(distances, neighbors - 1, axis=1)[:, neighbors - 1]
    if not np.isfinite(radius).all() or np.any(radius <= 0):
        raise ValueError("zero/invalid joint radius; prespecify tie handling or more neighbours")
    strict_radius = np.nextafter(radius, -np.inf)

    def counts(data):
        count = cKDTree(data).query_ball_point(data, strict_radius, p=np.inf, return_length=True)
        # Remove self and ALL temporally excluded points inside this marginal ball.
        for offset in range(-max_excluded + 1, max_excluded):
            a = np.arange(max(0, -offset), min(n, n - offset))
            b = a + offset
            excluded = np.abs(anchors[a] - anchors[b]) <= exclusion
            a, b = a[excluded], b[excluded]
            within = np.max(np.abs(data[a] - data[b]), axis=1) < radius[a]
            count[a[within]] -= 1
        if np.any(count < 0):
            raise AssertionError("negative neighbour count")
        return count

    nxz = counts(np.column_stack([x, z]))
    nyz = counts(np.column_stack([y, z]))
    nz = counts(z)
    return float(
        (digamma(neighbors) + np.mean(digamma(nz + 1) - digamma(nxz + 1) - digamma(nyz + 1)))
        / np.log(2)
    )


def te_tuples(source, target, *, history, delay, horizon, stride=1):
    """Build supported TE tuples and original anchors without compressing gaps."""
    for name, value in [
        ("history", history),
        ("delay", delay),
        ("horizon", horizon),
        ("stride", stride),
    ]:
        positive_int(value, name)
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.ndim != 1 or target.ndim != 1 or len(source) != len(target):
        raise ValueError("equal-length one-dimensional series required")
    anchors = np.arange((history - 1) * delay, len(target) - horizon, stride)
    past = target[anchors[:, None] - np.arange(history) * delay]
    future, current = target[anchors + horizon], source[anchors]
    valid = np.isfinite(past).all(axis=1) & np.isfinite(future) & np.isfinite(current)
    return current[valid], future[valid], past[valid], anchors[valid]


def shuffle_continuous_blocks(values, block_size, rng):
    """Finite signed values, same retained-observation convention as categorical."""
    from .resampling import shuffle_blocks

    values = np.asarray(values, float)
    valid = np.isfinite(values)
    indices = np.full(len(values), -1, dtype=int)
    indices[valid] = np.flatnonzero(valid)
    shuffled, blocks = shuffle_blocks(indices, block_size, rng)
    result = values.copy()
    result[valid] = values[shuffled[valid]]
    return result, blocks


def matched_clock_te(
    frame,
    source_name,
    target_name,
    *,
    kind="continuous",
    history=3,
    delay=30,
    horizons=(1, 10, 30, 100),
    neighbors=8,
    exclusion=30,
    block_size=500,
    surrogates=199,
    gap=970,
    seed=42,
    mask_columns=("c0", "c1"),
    exact_max_blocks=5,
):
    """Evaluate categorical or continuous TE on a held-out split under a shared missing mask."""
    import pandas as pd

    from .categorical import encode_labels, split_intervals
    from .information import _triples_te
    from .resampling import exact_block_permutations, exact_permutation_p, monte_carlo_p

    if kind not in {"categorical", "continuous"}:
        raise ValueError("kind must be 'categorical' or 'continuous'")
    if "time" in frame:
        time_axis(frame.time)
    intervals = split_intervals(len(frame), gap)
    train_slice = slice(*intervals[0])
    test_slice = slice(*intervals[2])
    mask = np.ones(len(frame), dtype=bool)
    for col in mask_columns:
        if col in frame:
            mask &= frame[col].notna().to_numpy()
    if kind == "continuous":
        x = frame[source_name].to_numpy(float, copy=True)
        y = frame[target_name].to_numpy(float, copy=True)
        for arr in (x, y):
            arr -= np.nanmean(arr[train_slice])
            arr /= np.nanstd(arr[train_slice])
        tie_noise = np.random.default_rng(518).normal(0.0, 1e-10, (2, len(frame)))
        x += tie_noise[0]
        y += tie_noise[1]
    else:
        x_codes = encode_labels(frame[source_name])
        y_codes = encode_labels(frame[target_name])
        x = np.where(x_codes >= 0, x_codes.astype(float), np.nan)
        y = np.where(y_codes >= 0, y_codes.astype(float), np.nan)
    x[~mask] = np.nan
    y[~mask] = np.nan
    x_test, y_test = x[test_slice], y[test_slice]

    def eval_horizon(series_x, h):
        a, b, z, anchors = te_tuples(series_x, y_test, history=history, delay=delay, horizon=h)
        if kind == "continuous":
            val = conditional_information(
                a, b, z, neighbors=neighbors, anchors=anchors, exclusion=exclusion
            )
            cells, singletons = None, None
        else:
            val, _, cells, singletons = _triples_te(a.astype(int), z.astype(int), b.astype(int))
        return {
            "history": history,
            "delay": delay,
            "horizon": h,
            "neighbors": neighbors if kind == "continuous" else None,
            "exclusion": exclusion if kind == "continuous" else None,
            "te_bits": val,
            "valid_tuples": len(anchors),
            "occupied_joint_cells": cells,
            "singleton_history_fraction": singletons,
        }

    observed = pd.DataFrame([eval_horizon(x_test, h) for h in horizons])
    n_retained = int(np.isfinite(x_test).sum())
    n_blocks = n_retained // block_size
    if n_blocks < 4:
        raise ValueError(f"need at least 4 retained blocks; found {n_blocks}")

    if exact_max_blocks and n_blocks <= exact_max_blocks:
        perms, _ = exact_block_permutations(x_test, block_size, max_blocks=exact_max_blocks)
        null_rows = []
        for idx, sx in enumerate(perms):
            vals = [eval_horizon(sx, h)["te_bits"] for h in horizons]
            null_rows.append(
                {
                    "replicate": idx,
                    "max_te_bits": max(vals),
                    **{f"h{h}": v for h, v in zip(horizons, vals)},
                }
            )
        null_df = pd.DataFrame(null_rows)
        p_val = exact_permutation_p(float(observed.te_bits.max()), null_df.max_te_bits)
        min_p = 1.0 / len(perms)
        test_ref = f"exact_all_{len(perms)}_block_permutations"
    else:
        rng = np.random.default_rng(seed)
        cache, null_rows = {}, []
        for rep in range(surrogates):
            sx, _ = shuffle_continuous_blocks(x_test, block_size, rng)
            key = sx.tobytes()
            if key not in cache:
                cache[key] = [eval_horizon(sx, h)["te_bits"] for h in horizons]
            vals = cache[key]
            null_rows.append(
                {
                    "replicate": rep,
                    "max_te_bits": max(vals),
                    **{f"h{h}": v for h, v in zip(horizons, vals)},
                }
            )
        null_df = pd.DataFrame(null_rows)
        p_val = monte_carlo_p(float(observed.te_bits.max()), null_df.max_te_bits)
        min_p = 1.0 / (surrogates + 1)
        test_ref = "monte_carlo_block_permutation"

    curve = observed.copy()
    curve["null_mean_bits"] = [float(null_df[f"h{h}"].mean()) for h in horizons]
    curve["excess_over_null_bits"] = curve.te_bits - curve.null_mean_bits
    summary = {
        "kind": kind,
        "source": source_name,
        "target": target_name,
        "block_size": block_size,
        "permutable_blocks": n_blocks,
        "max_te_bits": float(observed.te_bits.max()),
        "p_block_exchangeability": p_val,
        "minimum_p": min_p,
        "test_reference": test_ref,
        "intervals": intervals,
        "gap_samples": gap,
    }
    return curve, null_df, summary
