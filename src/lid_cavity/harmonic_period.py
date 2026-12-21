"""Label-invariant harmonic candidates with a genuinely held-out phase check.

These diagnostics do not certify a fundamental period or quasiperiodicity.
Missing times stay on the original clock. Candidate frequencies, refinement,
and template coefficients use the training prefix only.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks, periodogram

from .period import period_curve
from .validation import positive_int, time_axis


def indicator_spectrum(values, time):
    """Sum unstandardized indicator PSDs, invariant to permutations of labels.

    Missing rows receive zero *centered* indicators solely for the spectral
    diagnostic; this is a masked spectrum, not imputation of a category.
    The availability-window spectrum is returned to expose sampling effects.
    """
    _, dt = time_axis(time)
    codes, labels = pd.factorize(np.asarray(values), sort=False)
    valid = codes >= 0
    if len(codes) != len(time) or valid.sum() < 3 or len(labels) < 2:
        raise ValueError("need at least two observed categories and a matching time axis")
    indicators = (codes[:, None] == np.arange(len(labels))).astype(float)
    indicators -= indicators[valid].mean(axis=0)
    indicators[~valid] = 0
    frequency, power = periodogram(indicators, fs=1 / dt, window="hann", detrend=False, axis=0)
    _, mask_power = periodogram(valid.astype(float), fs=1 / dt, window="hann")
    return pd.DataFrame(
        {"frequency": frequency, "power": power.sum(axis=1), "availability_power": mask_power}
    )


def _basis(time, frequency, harmonics):
    angle = 2 * np.pi * time[:, None] * frequency * np.arange(1, harmonics + 1)
    return np.column_stack([np.ones(len(time)), np.cos(angle), np.sin(angle)])


def phase_template_check(values, time, *, train_samples, frequency, harmonics=6):
    """Fit Fourier indicator templates and evaluate on the untouched suffix.

    Brier probabilities are clipped to nonnegative values and normalized.
    The reference forecast is the training marginal distribution. Positive
    skill means improvement over this reference, not significance/causality.
    """
    t, dt = time_axis(time)
    positive_int(harmonics, "harmonics")
    positive_int(train_samples, "train_samples")
    if not 0 < frequency * harmonics < 0.5 / dt or train_samples >= len(t):
        raise ValueError("frequency/harmonics or training size outside admissible range")
    codes, labels = pd.factorize(np.asarray(values), sort=False)
    if len(codes) != len(t):
        raise ValueError("values must match time")
    valid = codes >= 0
    train = valid & (np.arange(len(t)) < train_samples)
    test = valid & ~train
    if train.sum() < 4 * harmonics or test.sum() < 2 or len(set(codes[train])) < 2:
        raise ValueError("insufficient variable training data or held-out observations")
    y = (codes[:, None] == np.arange(len(labels))).astype(float)
    design = _basis(t - t[0], frequency, harmonics)
    x, target = design[train], y[train]
    coefficient = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 1e-9, x.T @ target)
    fitted = design @ coefficient
    loss = float(np.mean(np.sum((fitted[train] - target) ** 2, axis=1)))
    probability = np.maximum(fitted, 0)
    probability /= probability.sum(axis=1, keepdims=True)
    marginal = target.mean(axis=0)
    brier = float(np.mean(np.sum((probability[test] - y[test]) ** 2, axis=1)))
    baseline = float(np.mean(np.sum((marginal - y[test]) ** 2, axis=1)))
    return dict(
        frequency=float(frequency),
        period=float(1 / frequency),
        harmonics=harmonics,
        train_loss=loss,
        test_brier=brier,
        baseline_brier=baseline,
        test_skill=1 - brier / baseline if baseline else 0.0,
        train_observed=int(train.sum()),
        test_observed=int(test.sum()),
    )


def harmonic_candidates(
    values, time, *, train_samples, min_period=2, max_period=24, harmonics=6, max_peaks=5
):
    """Test spectral peaks and their frequency divisors 1..4 as candidate bases.

    Top peaks above 5% of the strongest in-band peak seed the search. Each
    seed is refined within half its original Fourier bin (divided by its
    harmonic order). Suffix scores are never used in refinement or ranking.
    Return all candidates: aliases cannot in general be resolved by fit alone.
    """
    t, dt = time_axis(time)
    positive_int(train_samples, "train_samples")
    positive_int(max_peaks, "max_peaks")
    if not 0 < min_period < max_period or not train_samples < len(t):
        raise ValueError("invalid period bounds or training size")
    spectrum = indicator_spectrum(values[:train_samples], t[:train_samples])
    peaks = find_peaks(spectrum.power.to_numpy())[0]
    peaks = [i for i in peaks if 1 / max_period <= spectrum.frequency.iloc[i] <= 1 / min_period]
    peaks.sort(key=lambda i: -spectrum.power.iloc[i])
    if not peaks:
        return pd.DataFrame()
    peaks = [i for i in peaks if spectrum.power.iloc[i] >= 0.05 * spectrum.power.iloc[peaks[0]]]
    rows = []
    df = 1 / (train_samples * dt)
    codes, labels = pd.factorize(np.asarray(values[:train_samples]), sort=False)
    observed = codes >= 0
    target = (codes[observed, None] == np.arange(len(labels))).astype(float)
    train_time = t[:train_samples][observed] - t[0]

    def objective(f):
        design = _basis(train_time, f, harmonics)
        coefficient = np.linalg.solve(
            design.T @ design + np.eye(design.shape[1]) * 1e-9, design.T @ target
        )
        return float(np.mean(np.sum((design @ coefficient - target) ** 2, axis=1)))

    for rank, i in enumerate(peaks[:max_peaks], 1):
        for divisor in range(1, 5):
            seed = float(spectrum.frequency.iloc[i] / divisor)
            if not 1 / max_period <= seed <= 1 / min_period:
                continue
            low = max(1 / max_period, seed - 0.5 * df / divisor)
            high = min(1 / min_period, seed + 0.5 * df / divisor)

            grid = np.linspace(low, high, 11)
            best = int(np.argmin([objective(f) for f in grid]))
            lo, hi = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
            result = minimize_scalar(
                objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10}
            )
            frequency = float(result.x)
            row = phase_template_check(
                values, t, train_samples=train_samples, frequency=frequency, harmonics=harmonics
            )
            rows.append(
                dict(
                    **row,
                    spectral_peak_rank=rank,
                    frequency_divisor=divisor,
                    seed_frequency=seed,
                    training_frequency_spacing=df,
                )
            )
    return pd.DataFrame(rows).sort_values("train_loss").reset_index(drop=True)


def harmonic_diagnostic_case(
    frame: pd.DataFrame,
    *,
    state_column: str = "state",
    train_samples: int = 10000,
    harmonics: int = 6,
    sensitivity_harmonics: tuple[int, ...] = (3, 12),
    min_period: float = 2.0,
    max_period: float = 24.0,
    recurrence_max_period: float | None = None,
    max_peaks: int = 5,
):
    """Run indicator spectrum, harmonic phase-template candidates, and carrier recurrence."""
    values = frame[state_column].to_numpy()
    t = frame.time.to_numpy()
    candidates = harmonic_candidates(
        values,
        t,
        train_samples=train_samples,
        min_period=min_period,
        max_period=max_period,
        harmonics=harmonics,
        max_peaks=max_peaks,
    )
    spectrum = indicator_spectrum(values, t)
    if candidates.empty:
        return (
            candidates,
            spectrum,
            {
                "carrier_period": None,
                "carrier_test_skill": None,
                "training_best_period": None,
                "training_best_test_skill": None,
                "training_best_divisor": None,
                "recurrence_near_carrier": None,
                "missing_fraction": float(pd.isna(frame[state_column]).mean()),
            },
        )
    carriers = candidates[
        (candidates.spectral_peak_rank == 1) & (candidates.frequency_divisor == 1)
    ]
    carrier = carriers.iloc[0] if not carriers.empty else candidates.iloc[0]
    row = {
        "carrier_period": float(carrier.period),
        "carrier_test_skill": float(carrier.test_skill),
    }
    for h in sensitivity_harmonics:
        try:
            check = phase_template_check(
                values,
                t,
                train_samples=train_samples,
                frequency=float(carrier.frequency),
                harmonics=h,
            )
            row[f"test_skill_H{h}"] = float(check["test_skill"])
        except ValueError:
            row[f"test_skill_H{h}"] = None
    best = candidates.iloc[0]
    _, dt = time_axis(t)
    rec_upper = (
        min(len(t) * dt / 4.0, max(max_period, float(carrier.period) + 2.0))
        if recurrence_max_period is None
        else recurrence_max_period
    )
    rec_near = None
    if min_period <= rec_upper:
        try:
            rec_curve = period_curve(
                values,
                t,
                method="recurrence",
                min_period=min_period,
                max_period=rec_upper,
                categorical=True,
            )
            if not rec_curve.empty:
                nearest_idx = int((rec_curve.period - carrier.period).abs().argmin())
                if abs(float(rec_curve.period.iloc[nearest_idx]) - float(carrier.period)) <= (
                    0.55 * dt
                ):
                    rec_near = float(rec_curve.score.iloc[nearest_idx])
        except ValueError:
            rec_near = None
    row.update(
        training_best_period=float(best.period),
        training_best_test_skill=float(best.test_skill),
        training_best_divisor=int(best.frequency_divisor),
        recurrence_near_carrier=rec_near,
        missing_fraction=float(pd.isna(frame[state_column]).mean()),
    )
    return candidates, spectrum, row
