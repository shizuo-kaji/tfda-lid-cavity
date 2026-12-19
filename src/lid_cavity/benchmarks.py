"""Known stochastic, linear-Gaussian, chaotic, and synthetic COT benchmark generators."""

import numpy as np
import pandas as pd

from .validation import positive_int

KINDS = ("independent", "common_driver", "one_way", "synchronized", "two_way")
CONTINUOUS_KINDS = ("independent", "one_way", "common_driver", "synchrony", "two_way")


def benchmark_series(kind, *, samples=2400, seed=42):
    """Stochastic binary controls for categorical prediction and discrete TE."""
    if kind not in KINDS:
        raise ValueError(f"unknown benchmark: {kind}")
    positive_int(samples, "samples")
    rng = np.random.default_rng(seed)
    n = samples + 200
    x, y, driver = (rng.integers(0, 2, n) for _ in range(3))
    for t in range(1, n):
        driver[t] = driver[t - 1] if rng.random() < 0.7 else rng.integers(2)
        if kind == "independent":
            x[t] = x[t - 1] if rng.random() < 0.65 else rng.integers(2)
            y[t] = y[t - 1] if rng.random() < 0.65 else rng.integers(2)
        elif kind == "common_driver":
            x[t] = driver[t - 1] ^ int(rng.random() < 0.1)
            y[t] = driver[t - 1] ^ int(rng.random() < 0.1)
        elif kind == "one_way":
            x[t] = rng.integers(2)
            y[t] = x[t - 1] ^ int(rng.random() < 0.05)
        elif kind == "synchronized":
            x[t] = x[t - 1] if rng.random() < 0.65 else rng.integers(2)
            y[t] = x[t]
        else:
            x[t] = y[t - 1] ^ int(rng.random() < 0.1)
            y[t] = x[t - 1] ^ int(rng.random() < 0.1)
    return pd.DataFrame(
        {
            "time": np.arange(samples, dtype=float),
            "x": x[200:],
            "y": y[200:],
            "hidden_driver": driver[200:],
        }
    )


def continuous_te_series(kind, *, samples=1800, warmup=200, seed=42):
    """Autoregressive continuous controls demonstrating direct vs. hidden-driver TE."""
    if kind not in CONTINUOUS_KINDS:
        raise ValueError(f"unknown continuous benchmark: {kind}")
    positive_int(samples, "samples")
    positive_int(warmup, "warmup")
    rng = np.random.default_rng(seed)
    total = samples + warmup
    noise = rng.normal(size=(total, 3))
    x = np.zeros(total)
    y = np.zeros(total)
    z = np.zeros(total)
    for t in range(1, total):
        z[t] = 0.8 * z[t - 1] + noise[t, 2]
        if kind == "independent":
            x[t] = 0.6 * x[t - 1] + noise[t, 0]
            y[t] = 0.6 * y[t - 1] + noise[t, 1]
        elif kind == "one_way":
            x[t] = 0.6 * x[t - 1] + noise[t, 0]
            y[t] = 0.4 * y[t - 1] + 0.7 * x[t - 1] + noise[t, 1]
        elif kind == "two_way":
            x[t] = 0.4 * x[t - 1] + 0.4 * y[t - 1] + noise[t, 0]
            y[t] = 0.4 * y[t - 1] + 0.4 * x[t - 1] + noise[t, 1]
        elif kind == "common_driver":
            x[t] = z[t - 1] + 0.3 * noise[t, 0]
            y[t] = z[max(0, t - 2)] + 0.3 * noise[t, 1]
        else:
            x[t] = 0.6 * x[t - 1] + noise[t, 0]
            y[t] = x[t] + 0.02 * noise[t, 1]
    return pd.DataFrame(
        {
            "time": np.arange(samples, dtype=float),
            "x": x[warmup:],
            "y": y[warmup:],
            "hidden_driver": z[warmup:],
        }
    )


def coupled_logistic_series(kind, *, samples=1000, warmup=1000, seed=42):
    """Deterministic coupled logistic maps for strict temporal-exclusion CCM checks."""
    if kind not in CONTINUOUS_KINDS:
        raise ValueError(f"unknown coupled-logistic benchmark: {kind}")
    positive_int(samples, "samples")
    positive_int(warmup, "warmup")
    x, y, z = np.random.default_rng(seed).uniform(0.2, 0.6, 3)
    rows = []
    for t in range(samples + warmup):
        xn = x * (3.8 - 3.8 * x)
        yn = y * (3.7 - 3.7 * y)
        zn = 3.9 * z * (1 - z)
        if kind == "one_way":
            yn = y * (3.7 - 3.7 * y - 0.15 * x)
        elif kind == "two_way":
            xn = x * (3.8 - 3.8 * x - 0.1 * y)
            yn = y * (3.7 - 3.7 * y - 0.15 * x)
        elif kind == "common_driver":
            xn = x * (3.8 - 3.8 * x - 0.15 * z)
            yn = y * (3.7 - 3.7 * y - 0.15 * z)
        elif kind == "synchrony":
            yn = xn
        x, y, z = xn, yn, zn
        if t >= warmup:
            rows.append((float(t - warmup), x, y))
    return pd.DataFrame(rows, columns=["time", "x", "y"])


def synthetic_cot_raw(
    reynolds: int = 14000,
    *,
    samples: int = 2000,
    sample_step: float = 0.01,
    time_start: float = 5000.01,
    error_rate: float = 0.012,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic synthetic COT TSV and 4-observable energy frames mimicking flow regimes.

    Regimes:
      - reynolds < 14800: clean periodic 6-state cycle (base period ~ 5.14)
      - 14800 <= reynolds < 15400: carrier ~ 6.40 with subharmonic 3T0 state switching
      - reynolds >= 15400: phase-drifting multi-state dynamics with weakened recurrence
    """
    positive_int(samples, "samples")
    if sample_step <= 0 or not 0 <= error_rate < 0.5:
        raise ValueError("sample_step must be positive and 0 <= error_rate < 0.5")
    rng = np.random.default_rng(seed)
    t = time_start + np.arange(samples, dtype=float) * sample_step

    if reynolds < 14800:
        period = 5.14
        modulation = 0.0
        jitter_std = 0.004
    elif reynolds < 15400:
        period = 6.40
        modulation = 0.35
        jitter_std = 0.015
    else:
        period = 6.44
        modulation = 0.85
        jitter_std = 0.065

    phase_drift = np.cumsum(rng.normal(0.0, jitter_std * np.sqrt(sample_step), samples))
    omega = 2.0 * np.pi / period
    phi = omega * (t - time_start) + phase_drift
    sub = np.sin(phi / 3.0)

    templates = [
        ("B+{c+}", "[(50.0, 0.0)]"),
        ("B+{c+.c+}", "[(50.0, 0.0), (50.0, 50.0)]"),
        ("B+{c+(b++).c+}", "[(50.0, 0.0), (50.0, 50.0)]"),
        ("B+{c+.c+.c+}", "[(50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]"),
        ("B+{c+.c+(b++)}", "[(50.0, 0.0), (50.0, 50.0)]"),
        ("B+{c+.c+}", "[(50.0, 0.0), (0.0, 50.0)]"),
        ("B+{c+(b++).c+.c+}", "[(50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]"),
        ("B+{c+.c+(b++).c+}", "[(50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]"),
        ("B+{c+.c+.c+(b++)}", "[(50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]"),
    ]
    n_base = 6
    sector = np.floor(((phi % (2.0 * np.pi)) / (2.0 * np.pi)) * n_base).astype(int)
    cots, infos = [], []
    is_error = rng.random(samples) < error_rate
    for i in range(samples):
        if is_error[i]:
            cots.append("error")
            infos.append("[]")
            continue
        idx = int(sector[i])
        if modulation > 0.2 and idx in (2, 4) and sub[i] > (0.45 - 0.35 * modulation):
            idx = 6 + (int(np.floor((phi[i] / (2.0 * np.pi)))) % 3)
        cot_str, info_str = templates[idx]
        cots.append(cot_str)
        infos.append(info_str)

    energy = (
        0.092
        + 0.0025 * np.cos(phi)
        + 0.0009 * np.sin(2.0 * phi)
        + 0.0012 * modulation * np.cos(phi / 3.0)
        + rng.normal(0.0, 1e-5, samples)
    )
    enstrophy = (
        18.5
        + 0.55 * np.sin(phi + 0.35)
        + 0.22 * np.cos(2.0 * phi)
        + 0.30 * modulation * np.sin(phi / 3.0 + 0.2)
        + rng.normal(0.0, 2e-3, samples)
    )
    cot_df = pd.DataFrame({"time": np.round(t, 6), "cot": cots, "info": infos})
    energy_df = pd.DataFrame(
        {
            "step": np.arange(1, samples + 1),
            "flag": np.zeros(samples, dtype=int),
            "energy": energy,
            "enstrophy": enstrophy,
            "angular_momentum": -0.26 + 0.004 * np.cos(phi),
            "parinstrophy": 1200.0 + 35.0 * np.sin(phi),
            "time": np.round(t, 6),
        }
    )
    return cot_df, energy_df
