"""Period candidates, not confidence levels or tests of periodicity."""

import numpy as np
import pandas as pd
from scipy.signal import correlate, find_peaks, periodogram

from .validation import numeric_series, positive_int, time_axis

RESULT_COLUMNS = [
    "period",
    "score",
    "lag_samples",
    "method",
    "rank",
    "valid_pairs",
    "pair_coverage",
]


def period_curve(
    values,
    time,
    *,
    method="recurrence",
    min_period=None,
    max_period=None,
    categorical=False,
):
    """recurrence uses exact row equality; ACF/FFT require numeric observations.

    Numeric channels are standardized independently and their ACFs/PSDs averaged.
    Recurrence is corrected by the product of the two lagged marginal frequencies.
    All methods use a uniform physical time axis spanning at least four cycles.
    Recurrence retains missing rows and excludes only pairs touching a missing state;
    its scores are conditional on observed pairs, whose coverage is reported.
    """
    time, dt = time_axis(time)
    if isinstance(values, (pd.Series, pd.DataFrame)):
        values = values.to_numpy()
    elif isinstance(values, (list, tuple)):
        values = np.array(values, dtype=object if categorical else None)
        if values.dtype.kind in {"U", "S"}:
            values = np.array(list(values), dtype=object)
    else:
        values = np.asarray(values)
    if values.ndim not in (1, 2) or len(values) != len(time):
        raise ValueError("values must be a 1D/2D series matching time")
    if method not in {"recurrence", "acf", "fft"}:
        raise ValueError("method must be recurrence, acf or fft")
    if method != "recurrence" and categorical:
        raise ValueError(
            "categorical states require recurrence; numeric label distances are arbitrary"
        )
    min_period = 2 * dt if min_period is None else min_period
    max_period = len(time) * dt / 4 if max_period is None else max_period
    if not np.isfinite([min_period, max_period]).all() or not 0 < min_period <= max_period:
        raise ValueError("period bounds must be finite and 0 < min_period <= max_period")
    low = max(2, int(np.ceil(min_period / dt - 1e-6)))
    high = min(len(time) // 4, int(np.floor(max_period / dt + 1e-6)))
    if high < low:
        raise ValueError("need at least four cycles within the requested period bounds")
    if method == "recurrence":
        valid = ~pd.isna(values).reshape(len(values), -1).any(axis=1)
        keys = (
            values[valid].tolist() if values.ndim == 1 else list(map(tuple, values[valid].tolist()))
        )
        key_array = np.empty(len(keys), dtype=object)
        key_array[:] = keys
        valid_codes, unique = pd.factorize(key_array, sort=False)
        codes = np.full(len(values), -1, dtype=int)
        codes[valid] = valid_codes
        if len(unique) < 2:
            return pd.DataFrame(columns=RESULT_COLUMNS)
        scores, supports, coverage = [], [], []
        for lag in range(low, high + 1):
            a, b = codes[:-lag], codes[lag:]
            observed = (a >= 0) & (b >= 0)
            supports.append(int(observed.sum()))
            coverage.append(float(observed.mean()))
            a, b = a[observed], b[observed]
            if len(a) < 3 * lag:
                scores.append(0.0)
                continue
            chance = np.dot(
                np.bincount(a, minlength=len(unique)), np.bincount(b, minlength=len(unique))
            ) / float(len(a) ** 2)
            scores.append((np.mean(a == b) - chance) / (1 - chance) if chance < 1 else 0.0)
        curve, lags = np.asarray(scores), np.arange(low, high + 1, dtype=float)
    else:
        x = numeric_series(values).reshape(len(time), -1)
        scale = x.std(axis=0)
        x = x[:, scale > 0]
        if x.shape[1] == 0:
            return pd.DataFrame(columns=RESULT_COLUMNS)
        x = (x - x.mean(axis=0)) / x.std(axis=0)
        if method == "acf":
            acfs = [correlate(v, v, mode="full", method="fft")[len(v) - 1 :] / len(v) for v in x.T]
            curve = np.mean(acfs, axis=0)[low : high + 1]
            lags = np.arange(low, high + 1, dtype=float)
        else:
            frequency, psd = periodogram(x, fs=1 / dt, window="hann", detrend="constant", axis=0)
            power = psd.mean(axis=1)
            periods_all = np.divide(
                1.0, frequency, out=np.full_like(frequency, np.inf), where=frequency > 0
            )
            lags_all = periods_all / dt
            eff_min = max(2.0 * dt, float(min_period))
            eff_max = min(len(time) * dt / 4.0, float(max_period))
            mask = (periods_all >= eff_min - 1e-12) & (periods_all <= eff_max + 1e-12)
            lags = lags_all[mask][::-1]
            curve = (
                power[mask][::-1] / power.sum()
                if mask.any() and power.sum() > 0
                else np.zeros(int(mask.sum()))
            )
        supports = [len(time) - int(round(lag)) for lag in lags]
        coverage = [1.0] * len(lags)
    return pd.DataFrame(
        {
            "period": lags * dt,
            "score": curve,
            "lag_samples": lags,
            "method": method,
            "valid_pairs": supports,
            "pair_coverage": coverage,
        }
    )


def period_candidates(
    values,
    time,
    *,
    method="recurrence",
    min_period=None,
    max_period=None,
    max_candidates=5,
    categorical=False,
):
    """Rank positive interior peaks; no significance or fundamental-period claim."""
    positive_int(max_candidates, "max_candidates")
    profile = period_curve(
        values,
        time,
        method=method,
        min_period=min_period,
        max_period=max_period,
        categorical=categorical,
    )
    if profile.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    curve = profile.score.to_numpy()
    lags = profile.lag_samples.to_numpy()
    # Bounds are search limits, not artificial peaks. Widen the interval when a
    # candidate is expected at a bound; only interior maxima are reported.
    peaks, _ = find_peaks(curve)
    floor = max(1e-14, float(np.max(curve)) * 1e-12)
    indices = [i for i in peaks if curve[i] > floor]
    ranked = sorted(indices, key=lambda i: (-curve[i], lags[i]))
    # Ties at recurrence harmonics select the shortest. No arbitrary score renormalization.
    if ranked:
        best = curve[ranked[0]]
        tied = [i for i in ranked if np.isclose(curve[i], best, rtol=1e-9, atol=1e-12)]
        first = min(tied, key=lambda i: lags[i])
        ranked.remove(first)
        ranked.insert(0, first)
    result = profile.iloc[ranked[:max_candidates]].copy()
    result["rank"] = np.arange(1, len(result) + 1)
    return result[RESULT_COLUMNS].reset_index(drop=True)


def compare_period_windows(
    frame, *, state_column="state", observable="energy", window_samples, min_period, max_period
):
    """Same non-overlapping physical windows for recurrence, ACF and Hann PSD.

    Reports every candidate and window-to-window variability. No confidence claim
    or declaration of periodic/quasiperiodic dynamics is made from disagreement.
    """
    _, dt = time_axis(frame.time)
    positive_int(window_samples, "window_samples")
    if window_samples * dt + 1e-8 < 4 * max_period:
        raise ValueError("each window must span at least four maximum candidate periods")
    if len(frame) // window_samples < 2:
        raise ValueError("at least two complete non-overlapping windows required")
    records = []
    for window, start in enumerate(range(0, len(frame) - window_samples + 1, window_samples)):
        part = frame.iloc[start : start + window_samples]
        for method, column in [
            ("recurrence", state_column),
            ("acf", observable),
            ("fft", observable),
        ]:
            candidates = period_candidates(
                part[column].to_numpy(),
                part.time,
                method=method,
                min_period=min_period,
                max_period=max_period,
                categorical=method == "recurrence",
            )
            shared = {
                "window": window,
                "method": method,
                "observable": column,
                "time_start": float(part.time.iloc[0]),
                "time_last": float(part.time.iloc[-1]),
                "sample_step": dt,
                "frequency_resolution": 1 / (window_samples * dt),
                "discarded_tail_samples": len(frame) % window_samples,
            }
            if candidates.empty:
                records.append({**shared, "status": "no_candidate", "rank": 0})
            else:
                records.extend(
                    {**shared, "status": "candidate", **row}
                    for row in candidates.to_dict("records")
                )
    candidates = pd.DataFrame(records)
    if "period" not in candidates:
        candidates["period"] = np.nan
    summary = (
        candidates[candidates["rank"] == 1]
        .groupby(["method", "observable"])
        .period.agg(
            windows_with_candidate="count", mean="mean", std="std", minimum="min", maximum="max"
        )
        .reset_index()
    )
    all_methods = pd.DataFrame(
        {
            "method": ["recurrence", "acf", "fft"],
            "observable": [state_column, observable, observable],
        }
    )
    summary = all_methods.merge(summary, on=["method", "observable"], how="left")
    summary["windows_with_candidate"] = summary.windows_with_candidate.fillna(0).astype(int)
    summary["total_windows"] = len(frame) // window_samples
    return candidates, summary
