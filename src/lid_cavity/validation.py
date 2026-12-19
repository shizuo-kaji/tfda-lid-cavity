"""Shared sampling and parameter contracts; missing samples are never compressed."""

import numpy as np


def positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def time_axis(time, *, uniform=True):
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all():
        raise ValueError("time must contain at least two finite samples")
    differences = np.diff(time)
    if np.any(differences <= 0):
        raise ValueError("time must be strictly increasing; duplicates are not allowed")
    dt = float(np.median(differences))
    if uniform and not np.allclose(differences, dt, rtol=1e-6, atol=1e-9):
        raise ValueError("uniform, gap-free sampling is required; select a contiguous interval")
    return time, dt


def numeric_series(values):
    x = np.asarray(values, dtype=float)
    if x.ndim not in (1, 2) or not x.size or not np.isfinite(x).all():
        raise ValueError("series must be a nonempty finite 1D or 2D array")
    return x
