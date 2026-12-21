"""Reproducible numeric CCM diagnostics; cross-map skill is not a causal verdict."""

import importlib.metadata

import numpy as np
import pandas as pd

from .validation import positive_int, time_axis


def convergence(
    frame,
    *,
    columns,
    target,
    dimension,
    delay,
    library_sizes,
    samples=100,
    seeds=(42,),
    horizons=(0,),
    exclusion_radius=None,
):
    """Return both cross-map directions for each L, seed and signed target horizon.

    Columns a:b means reconstruct b from manifold a; candidate causal direction b->a.
    Negative target horizons reconstruct the past. tau is always -delay.
    The wrapper is pinned to pyEDM 2.3.1 and runs sequentially for portability.
    """
    positive_int(dimension, "dimension")
    positive_int(delay, "delay")
    positive_int(samples, "samples")
    if columns == target or "time" in {columns, target}:
        raise ValueError("columns and target must be different non-time signals")
    data = frame[["time", columns, target]].copy().astype(float)
    time_axis(data.time)
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError(
            "CCM requires finite observations; repair missing exports or select a complete window"
        )
    if any(data[name].nunique() < 2 for name in [columns, target]):
        raise ValueError("CCM correlation is undefined for a constant signal")
    span = (dimension - 1) * delay
    radius = span if exclusion_radius is None else exclusion_radius
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("exclusion_radius must be a nonnegative integer")
    sizes = sorted(set(positive_int(n, "library size") for n in library_sizes))
    if len(sizes) < 2 or sizes[0] < dimension + 2:
        raise ValueError("use at least two library sizes, each >= dimension + 2")
    if not seeds or not horizons:
        raise ValueError("at least one seed and horizon are required")
    for seed in seeds:
        positive_int(seed, "seed")
    if any(isinstance(h, bool) or not isinstance(h, (int, np.integer)) for h in horizons):
        raise ValueError("horizons must be signed integer sample offsets")
    available = len(data) - span - max(abs(h) for h in horizons)
    if sizes[-1] > available or available - 2 * radius - 1 < dimension + 1:
        raise ValueError(
            "not enough embedded samples for the library, horizon and exclusion radius"
        )
    try:
        version = importlib.metadata.version("pyEDM")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("install lid-cavity[ccm] to run CCM") from exc
    if version != "2.3.1":
        raise RuntimeError(
            f"expected pyEDM 2.3.1, found {version}; validate before changing the pin"
        )
    from .ccm_neighbors import strict_ccm

    results = []
    for horizon in horizons:
        for seed in seeds:
            # Calling one L at a time avoids pyEDM's special interpretation of three sizes.
            for size in sizes:
                output = strict_ccm(
                    dataFrame=data,
                    columns=columns,
                    target=target,
                    E=dimension,
                    tau=-delay,
                    Tp=horizon,
                    libSizes=[size],
                    sample=samples,
                    seed=seed,
                    exclusionRadius=radius,
                    sequential=True,
                    showPlot=False,
                    # Raw inputs were checked above. pyEDM must trim NaNs introduced
                    # by its own delay embedding at the beginning of the series.
                    ignoreNan=True,
                )
                for manifold, reconstructed in [(columns, target), (target, columns)]:
                    rho = float(output[f"{manifold}:{reconstructed}"].iloc[0])
                    if not np.isfinite(rho):
                        raise ValueError(
                            "CCM returned nonfinite skill; inspect ties and library support"
                        )
                    results.append(
                        {
                            "manifold": manifold,
                            "reconstructed": reconstructed,
                            "candidate_driver": reconstructed,
                            "candidate_effect": manifold,
                            "library_size": size,
                            "rho": rho,
                            "seed": seed,
                            "samples": samples,
                            "target_horizon": horizon,
                            "dimension": dimension,
                            "delay_samples": delay,
                            "exclusion_radius": radius,
                            "neighbor_backend": "strict_original_time_exact_distances",
                        }
                    )
    return pd.DataFrame(results)


def tuned_convergence(
    frame,
    *,
    columns,
    target,
    dimensions,
    delays,
    tuning_horizon,
    library_sizes,
    samples=100,
    seeds=(42,),
    horizons=(0,),
    exclusion_radius=None,
    gap=None,
):
    """Train->validation self forecasting chooses E/tau; final CCM uses test only."""
    from scipy.spatial import cKDTree

    from .categorical import split_intervals

    time_axis(frame.time)
    positive_int(tuning_horizon, "tuning_horizon")
    if not dimensions or not delays or not horizons:
        raise ValueError("nonempty embedding grid and horizons required")
    for value in [*dimensions, *delays]:
        positive_int(value, "embedding grid")
    span = (max(dimensions) - 1) * max(delays)
    required_gap = span + max(tuning_horizon, max(abs(h) for h in horizons))
    gap = required_gap if gap is None else gap
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < required_gap:
        raise ValueError("gap must cover embedding span and prediction horizon")
    intervals = split_intervals(len(frame), gap)
    tables, selected = [], {}
    for name in [columns, target]:
        x = frame[name].to_numpy(dtype=float)
        if not np.isfinite(x).all() or np.std(x[: intervals[0][1]]) == 0:
            raise ValueError("numeric CCM tuning requires a finite, nonconstant training signal")
        records = []
        for dimension in dimensions:
            for delay in delays:
                clouds = []
                for start, stop in intervals[:2]:
                    anchors = np.arange(start + span, stop - tuning_horizon)
                    clouds.append(
                        (
                            x[anchors[:, None] - np.arange(dimension) * delay],
                            x[anchors + tuning_horizon],
                        )
                    )
                (library, truth_train), (queries, truth_valid) = clouds
                if len(library) < dimension + 1 or not len(queries):
                    raise ValueError("insufficient train/validation support for the entire grid")
                distances, neighbors = cKDTree(library).query(queries, k=dimension + 1)
                weights = np.exp(-distances / np.maximum(distances[:, :1], 1e-12))
                weights /= weights.sum(axis=1, keepdims=True)
                prediction = np.sum(truth_train[neighbors] * weights, axis=1)
                records.append(
                    {
                        "signal": name,
                        "dimension": dimension,
                        "delay": delay,
                        "validation_mse": float(np.mean((truth_valid - prediction) ** 2)),
                        "persistence_mse": float(np.mean((truth_valid - queries[:, 0]) ** 2)),
                        "validation_samples": len(queries),
                    }
                )
        table = pd.DataFrame(records).sort_values(["validation_mse", "dimension", "delay"])
        winner = table.iloc[0]
        selected[name] = (int(winner.dimension), int(winner.delay))
        tables.append(table)
    test_start, test_stop = intervals[2]
    curves = []
    for dimension, delay in sorted(set(selected.values())):
        curve = convergence(
            frame.iloc[test_start:test_stop].reset_index(drop=True),
            columns=columns,
            target=target,
            dimension=dimension,
            delay=delay,
            library_sizes=library_sizes,
            samples=samples,
            seeds=seeds,
            horizons=horizons,
            exclusion_radius=exclusion_radius,
        )
        names = [name for name, setting in selected.items() if setting == (dimension, delay)]
        curves.append(curve[curve.manifold.isin(names)])
    return (
        pd.concat(curves, ignore_index=True),
        pd.concat(tables, ignore_index=True),
        {
            "intervals": intervals,
            "gap_samples": gap,
            "tuning_horizon": tuning_horizon,
            "selected": selected,
            "interpretation": "numeric CCM diagnostics, not a causal verdict",
        },
    )


def scaling_sensitivity(
    frame,
    *,
    columns,
    target,
    intervals,
    selected,
    library_sizes=(100, 1000),
    samples=10,
    seeds=(42,),
    horizons=(0,),
    exclusion_radius=500,
):
    """Compare raw vs. training-standardized CCM skill under pyEDM's weight floor."""
    scaled = frame.copy()
    train_slice = slice(*intervals[0])
    test_slice = slice(*intervals[2])
    for name in (columns, target):
        train_vals = frame[name].iloc[train_slice]
        scaled[name] = (frame[name] - train_vals.mean()) / train_vals.std(ddof=0)
    normalized = {name: tuple(int(x) for x in setting) for name, setting in selected.items()}
    rows = []
    for dimension, delay in sorted(set(normalized.values())):
        keep = [name for name, setting in normalized.items() if setting == (dimension, delay)]
        for label, df in (("raw", frame), ("training_standardized", scaled)):
            curve = convergence(
                df.iloc[test_slice].reset_index(drop=True),
                columns=columns,
                target=target,
                dimension=dimension,
                delay=delay,
                library_sizes=library_sizes,
                samples=samples,
                seeds=seeds,
                horizons=horizons,
                exclusion_radius=exclusion_radius,
            )
            rows.append(curve[curve.manifold.isin(keep)].assign(scaling=label))
    combined = pd.concat(rows, ignore_index=True)
    pivoted = combined.pivot(
        index=["manifold", "reconstructed", "library_size", "target_horizon", "seed"],
        columns="scaling",
        values="rho",
    ).reset_index()
    pivoted["scaled_minus_raw"] = pivoted["training_standardized"] - pivoted["raw"]
    return combined, pivoted
