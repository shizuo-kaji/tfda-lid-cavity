"""Equal-window statistics and controlled comparisons for externally generated DNS cases."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import periodogram

from .graph import build_graph, graph_metrics
from .io import OBSERVABLES
from .validation import positive_int, time_axis

FACTORS = ("grid_points", "solver_dt", "threshold", "sample_step", "initial_condition")


def window_diagnostics(frame, *, window_samples, sample_step, error_policy="skip"):
    """Return window statistics, occupancies, transitions, PSD and discovery curves."""
    positive_int(window_samples, "window_samples")
    _, dt = time_axis(frame.time)
    if not np.isclose(dt, sample_step, rtol=1e-6, atol=1e-9):
        raise ValueError("case sample_step disagrees with its timestamps")
    if len(frame) // window_samples < 2:
        raise ValueError("two full windows required for stability comparisons")
    records, occupancy, transitions, psds, discoveries = [], [], [], [], []
    for window, start in enumerate(range(0, len(frame) - window_samples + 1, window_samples)):
        part = frame.iloc[start : start + window_samples].reset_index(drop=True)
        graph = build_graph(part, sample_step=sample_step, error_policy=error_policy).graph
        row = {
            "window": window,
            "time_start": float(part.time.iloc[0]),
            "time_last": float(part.time.iloc[-1]),
            "window_time": window_samples * dt,
            "invalid_fraction": float(part.state.isna().mean()),
            **graph_metrics(graph),
        }
        counts = part.state.value_counts()
        occupancy.extend(
            {"window": window, "state": state, "probability": float(count / counts.sum())}
            for state, count in counts.items()
        )
        transition_total = sum(d["weight"] for _, _, d in graph.edges(data=True))
        transitions.extend(
            {
                "window": window,
                "source": a,
                "target": b,
                "count": d["weight"],
                "probability": d["weight"] / transition_total,
            }
            for a, b, d in graph.edges(data=True)
        )
        for name in OBSERVABLES:
            if name not in part:
                continue
            x = part[name].to_numpy(float)
            row[f"{name}_missing"] = int(np.count_nonzero(~np.isfinite(x)))
            if np.isfinite(x).all():
                row[f"{name}_mean"] = float(x.mean())
                row[f"{name}_variance"] = float(x.var(ddof=1))
                frequencies, psd = periodogram(x, fs=1 / dt, window="hann")
                psds.extend(
                    {"window": window, "observable": name, "frequency": float(f), "psd": float(p)}
                    for f, p in zip(frequencies, psd)
                )
        for stop in np.unique(
            np.linspace(max(2, window_samples // 10), window_samples, 10, dtype=int)
        ):
            discoveries.append(
                {
                    "window": window,
                    "elapsed_time": stop * dt,
                    "observed_samples": int(part.state.iloc[:stop].notna().sum()),
                    "states_discovered": int(part.state.iloc[:stop].nunique()),
                }
            )
        records.append(row)
    return {
        "windows": pd.DataFrame(records),
        "occupancy": pd.DataFrame(occupancy, columns=["window", "state", "probability"]),
        "transitions": pd.DataFrame(
            transitions, columns=["window", "source", "target", "count", "probability"]
        ),
        "psd": pd.DataFrame(psds, columns=["window", "observable", "frequency", "psd"]),
        "discovery": pd.DataFrame(discoveries),
    }


def distribution_distance(a, b, keys):
    if a.empty or b.empty:
        return None
    left = a.groupby(keys).probability.mean()
    right = b.groupby(keys).probability.mean()
    # Sum over a fixed number of windows, counting absent states/edges as zero.
    return float(np.abs(left.subtract(right, fill_value=0)).sum() / 2)


def average_distribution(table, keys, windows):
    if table.empty:
        return pd.DataFrame(columns=[*keys, "probability"])
    active_windows = int(table["window"].nunique()) if "window" in table else windows
    denom = active_windows if keys == ["source", "target"] and active_windows > 0 else windows
    result = table.groupby(keys, as_index=False).probability.sum()
    result.probability /= denom
    return result


def compare_cases(cases, outputs):
    rows = []
    for a, b in combinations(cases, 2):
        if a["reynolds"] != b["reynolds"] or a["id"] not in outputs or b["id"] not in outputs:
            continue
        changed = [factor for factor in FACTORS if a[factor] != b[factor]]
        if len(changed) != 1:
            continue
        left, right = outputs[a["id"]], outputs[b["id"]]
        row = {
            "reference": a["id"],
            "comparison": b["id"],
            "factor": changed[0],
            "reference_value": a[changed[0]],
            "comparison_value": b[changed[0]],
        }
        for name in ["occupancy", "transitions"]:
            keys = ["state"] if name == "occupancy" else ["source", "target"]
            left_distribution = average_distribution(left[name], keys, len(left["windows"]))
            right_distribution = average_distribution(right[name], keys, len(right["windows"]))
            row[f"{name}_total_variation"] = distribution_distance(
                left_distribution, right_distribution, keys
            )
        for name in OBSERVABLES:
            column = f"{name}_mean"
            if column in left["windows"] and column in right["windows"]:
                x, y = left["windows"][column], right["windows"][column]
                row[f"{name}_mean_difference"] = float(y.mean() - x.mean())
                row[f"{name}_reference_window_std"] = float(x.std())
                row[f"{name}_comparison_window_std"] = float(y.std())
        rows.append(row)
    return pd.DataFrame(rows)


def growth_models(window_table):
    """Fit on early windows, score late windows; compare counts at fixed duration.

    Descriptive model comparison, not a test of universality or a confidence
    interval for a critical exponent. Requires >=6 Re and >=2 windows at each Re.
    """
    if window_table.reynolds.nunique() < 6:
        raise ValueError("growth comparison requires at least six Reynolds numbers")
    if window_table.groupby("reynolds").size().min() < 2:
        raise ValueError("growth comparison requires two windows per Reynolds number")
    if np.ptp(window_table.window_time) > 1e-6:
        raise ValueError("growth comparison requires equal physical window lengths")
    table = window_table.sort_values(["reynolds", "window"]).copy()
    table["test"] = (
        table.groupby("reynolds").cumcount()
        >= table.groupby("reynolds").window.transform("size") // 2
    )
    origin, scale = table.reynolds.min(), np.ptp(table.reynolds)
    x = ((table.reynolds - origin) / scale).to_numpy()
    y = table.nodes.to_numpy(float)
    train = ~table.test.to_numpy()
    models = {
        "smooth_quadratic": (
            lambda p, z: p[0] + p[1] * z + p[2] * z**2,
            [y[train].mean(), 0, 0],
            ([-np.inf] * 3, [np.inf] * 3),
        ),
        "hinge": (
            lambda p, z: p[0] + p[1] * z + p[2] * np.maximum(z - p[3], 0),
            [y[train].mean(), 0, 1, 0.5],
            ([-np.inf, -np.inf, -np.inf, 0.05], [np.inf, np.inf, np.inf, 0.95]),
        ),
        "power_onset": (
            lambda p, z: p[0] + p[1] * np.maximum(z - p[2], 0) ** p[3],
            [max(0, y[train].min()), max(1, np.ptp(y[train])), 0.5, 1],
            ([0, 0, 0.05, 0.1], [np.inf, np.inf, 0.95, 5]),
        ),
    }
    summaries, predictions = [], []
    for name, (model, initial, bounds) in models.items():
        fits = []
        for guess in [0.2, 0.5, 0.8]:
            start = initial.copy()
            if name == "hinge":
                start[3] = guess
            if name == "power_onset":
                start[2] = guess
            fit = least_squares(lambda p: model(p, x[train]) - y[train], start, bounds=bounds)
            if fit.success:
                fits.append(fit)
        if not fits:
            raise RuntimeError(f"{name} optimization failed")
        best = min(fits, key=lambda fit: fit.cost)
        predicted = model(best.x, x)
        summary = {
            "model": name,
            "train_rmse": float(np.sqrt(np.mean((y[train] - predicted[train]) ** 2))),
            "test_rmse": float(np.sqrt(np.mean((y[~train] - predicted[~train]) ** 2))),
            "parameters": best.x.tolist(),
        }
        if name in {"hinge", "power_onset"}:
            summary["estimated_re_onset"] = float(
                origin + scale * best.x[3 if name == "hinge" else 2]
            )
        if name == "power_onset":
            summary["descriptive_exponent"] = float(best.x[3])
        summaries.append(summary)
        prediction = table[["reynolds", "window", "nodes", "test"]].copy()
        prediction["model"], prediction["prediction"] = name, predicted
        predictions.append(prediction)
    return pd.DataFrame(summaries), pd.concat(predictions, ignore_index=True)
