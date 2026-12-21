"""Held-out categorical reconstruction and incremental prediction, not numeric CCM."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .resampling import monte_carlo_p, shuffle_blocks
from .validation import positive_int, time_axis


def encode_labels(values):
    values = np.asarray(values, dtype=object)
    if values.ndim != 1:
        raise ValueError("categorical observations must be one-dimensional")
    return pd.factorize(values, sort=False)[0]


@dataclass(frozen=True)
class PredictionConfig:
    dimensions: tuple = (2, 3, 5)
    delays: tuple = (1, 5, 10)
    horizons: tuple = (-10, 0, 10)
    library_sizes: tuple = (100, 300, 800)
    seeds: tuple = (42, 43, 44)
    neighbors: int = 20
    prediction_stride: int = 10
    tuning_horizon: int = 10
    gap: int | None = None
    surrogates: int = 99
    block_size: int = 100

    def validate(self):
        for name in ("dimensions", "delays", "library_sizes", "seeds"):
            if not getattr(self, name):
                raise ValueError(f"{name} must be nonempty")
            for value in getattr(self, name):
                positive_int(value, name)
        for name in (
            "neighbors",
            "prediction_stride",
            "tuning_horizon",
            "surrogates",
            "block_size",
        ):
            positive_int(getattr(self, name), name)
        if len(set(self.library_sizes)) < 2 or min(self.library_sizes) < self.neighbors:
            raise ValueError("at least two library sizes, each >= neighbors, required")
        if not self.horizons or any(
            isinstance(h, bool) or not isinstance(h, int) for h in self.horizons
        ):
            raise ValueError("horizons must be signed integer offsets")
        if not any(h > 0 for h in self.horizons):
            raise ValueError("include a positive horizon for incremental prediction")
        width = (max(self.dimensions) - 1) * max(self.delays)
        horizon = max(self.tuning_horizon, max(abs(h) for h in self.horizons))
        gap = width + horizon if self.gap is None else self.gap
        if isinstance(gap, bool) or not isinstance(gap, int) or gap < width + horizon:
            raise ValueError("gap must cover maximum embedding span plus horizon")
        if self.block_size <= width + horizon:
            raise ValueError("block_size must exceed maximum embedding span plus horizon")
        return gap


def split_intervals(length, gap):
    if isinstance(gap, bool) or not isinstance(gap, (int, np.integer)) or gap < 0:
        raise ValueError("gap must be a nonnegative integer")
    usable = length - 2 * int(gap)
    if usable < 30:
        raise ValueError("series too short for separated train/validation/test intervals")
    train_end = usable // 2
    valid_start = train_end + gap
    valid_end = valid_start + usable // 4
    return ((0, train_end), (valid_start, valid_end), (valid_end + gap, length))


def examples(source, target, interval, source_embedding, target_embedding, horizon, stride=1):
    """Common anchors for every compared model; skip incomplete tuples, not timestamps."""
    start, stop = interval
    e_source, tau_source = source_embedding
    e_target, tau_target = target_embedding
    width = max((e_source - 1) * tau_source, (e_target - 1) * tau_target)
    anchors = np.arange(start + max(width, -horizon), stop - max(horizon, 0), stride)
    sx = source[anchors[:, None] - np.arange(e_source) * tau_source]
    tx = target[anchors[:, None] - np.arange(e_target) * tau_target]
    y = target[anchors + horizon]
    valid = (sx >= 0).all(axis=1) & (tx >= 0).all(axis=1) & (y >= 0)
    return sx[valid], tx[valid], y[valid], anchors[valid]


def probabilities(library, labels, queries, classes, neighbors):
    """Uniform k-neighbor probabilities including ALL ties at the kth distance."""
    if len(library) < neighbors or not len(queries):
        raise ValueError("insufficient library or prediction support")
    prior = np.bincount(labels, minlength=classes) / len(labels)
    indicators = np.eye(classes)[labels]
    result = []
    for start in range(0, len(queries), 128):
        distances = cdist(queries[start : start + 128], library, metric="hamming")
        cutoff = np.partition(distances, neighbors - 1, axis=1)[:, neighbors - 1]
        weights = distances <= cutoff[:, None] + 1e-12
        # One prior pseudocount avoids unstable predictions in small neighborhoods.
        result.append((weights @ indicators + prior) / (weights.sum(axis=1)[:, None] + 1))
    return np.vstack(result)


def brier(probability, truth):
    return float(
        np.mean(np.sum(probability**2, axis=1) - 2 * probability[np.arange(len(truth)), truth] + 1)
    )


def tune(series, intervals, config):
    """Select E/tau by self future prediction from train to validation only."""
    classes = int(series.max()) + 1
    records, candidates = [], []
    common_library = common_prediction = None
    for dimension, delay in product(config.dimensions, config.delays):
        setting = (dimension, delay)
        library = examples(series, series, intervals[0], setting, setting, config.tuning_horizon)
        prediction = examples(series, series, intervals[1], setting, setting, config.tuning_horizon)
        common_library = (
            library[3] if common_library is None else np.intersect1d(common_library, library[3])
        )
        common_prediction = (
            prediction[3]
            if common_prediction is None
            else np.intersect1d(common_prediction, prediction[3])
        )
        candidates.append((dimension, delay, library, prediction))
    common_prediction = common_prediction[:: config.prediction_stride]
    for dimension, delay, library, prediction in candidates:
        train_indices = np.searchsorted(library[3], common_library)
        pred_indices = np.searchsorted(prediction[3], common_prediction)
        lx, ly = library[0][train_indices], library[2][train_indices]
        px, py = prediction[0][pred_indices], prediction[2][pred_indices]
        if len(ly) < config.neighbors or not len(py):
            raise ValueError("insufficient train/validation observations for the declared grid")
        estimate = probabilities(lx, ly, px, classes, config.neighbors)
        prior = np.bincount(ly, minlength=classes) / len(ly)
        records.append(
            {
                "dimension": dimension,
                "delay": delay,
                "brier": brier(estimate, py),
                "marginal_brier": brier(np.tile(prior, (len(py), 1)), py),
                "validation_samples": len(py),
                "library_samples": len(ly),
                "unique_histories": len(np.unique(lx, axis=0)),
            }
        )
    table = pd.DataFrame(records).sort_values(["brier", "dimension", "delay"])
    winner = table.iloc[0]
    return (int(winner.dimension), int(winner.delay)), table


def reconstruction_curve(source, target, intervals, source_embedding, target_embedding, config):
    classes = int(target.max()) + 1
    records = []
    for horizon in config.horizons:
        training = [
            examples(source, target, part, source_embedding, target_embedding, horizon)
            for part in intervals[:2]
        ]
        sx, tx, y, _ = [np.concatenate([part[i] for part in training]) for i in range(4)]
        ps, pt, truth, anchors = examples(
            source,
            target,
            intervals[2],
            source_embedding,
            target_embedding,
            horizon,
            config.prediction_stride,
        )
        if len(y) < max(config.library_sizes) or not len(truth):
            raise ValueError(
                f"insufficient support at horizon {horizon}: library={len(y)}, test={len(truth)}"
            )
        for seed in config.seeds:
            ordering = np.random.default_rng(seed).permutation(len(y))
            for size in sorted(set(config.library_sizes)):
                subset = ordering[:size]
                prior = np.bincount(y[subset], minlength=classes) / size
                scores = {"marginal": brier(np.tile(prior, (len(truth), 1)), truth)}
                for name, library, queries in [
                    ("crossmap", sx, ps),
                    ("own_history", tx, pt),
                    ("joint_history", np.column_stack([sx, tx]), np.column_stack([ps, pt])),
                ]:
                    scores[name] = brier(
                        probabilities(
                            library[subset], y[subset], queries, classes, config.neighbors
                        ),
                        truth,
                    )
                records.append(
                    {
                        "horizon": horizon,
                        "library_size": size,
                        "seed": seed,
                        "test_samples": len(truth),
                        "test_first_anchor": int(anchors[0]),
                        "test_last_anchor": int(anchors[-1]),
                        **{f"{name}_brier": value for name, value in scores.items()},
                        "incremental_gain": scores["own_history"] - scores["joint_history"],
                        "crossmap_gain": scores["marginal"] - scores["crossmap"],
                    }
                )
    return pd.DataFrame(records)


def max_gain(curve):
    return float(
        curve[curve.horizon > 0].groupby(["horizon", "library_size"]).incremental_gain.mean().max()
    )


def categorical_analysis(frame, source_name, target_name, config):
    """Test incremental source history under a block-exchangeability null.

    The max statistic covers declared positive horizons and library sizes; every
    surrogate retunes source E/tau on the training/validation intervals. Target
    tuning is invariant to source permutation and is reused. No causal verdict.
    """
    gap = config.validate()
    _, dt = time_axis(frame.time)
    source, target = encode_labels(frame[source_name]), encode_labels(frame[target_name])
    if max(source) < 1 or max(target) < 1:
        raise ValueError("source and target must each have at least two observed states")
    intervals = split_intervals(len(frame), gap)
    source_embedding, source_tuning = tune(source, intervals, config)
    target_embedding, target_tuning = tune(target, intervals, config)
    curve = reconstruction_curve(
        source, target, intervals, source_embedding, target_embedding, config
    )
    statistic = max_gain(curve)
    rng = np.random.default_rng(config.seeds[0])
    null_rows = []
    for replicate in range(config.surrogates):
        surrogate = source.copy()
        usable = []
        for start, end in intervals:
            surrogate[start:end], count = shuffle_blocks(source[start:end], config.block_size, rng)
            usable.append(count)
        selected, _ = tune(surrogate, intervals, config)
        null_curve = reconstruction_curve(
            surrogate, target, intervals, selected, target_embedding, config
        )
        null_rows.append(
            {
                "replicate": replicate,
                "max_gain": max_gain(null_curve),
                "source_dimension": selected[0],
                "source_delay": selected[1],
                "permutable_blocks_train": usable[0],
                "permutable_blocks_validation": usable[1],
                "permutable_blocks_test": usable[2],
            }
        )
    null = pd.DataFrame(null_rows)
    tuning = pd.concat(
        [source_tuning.assign(signal=source_name), target_tuning.assign(signal=target_name)],
        ignore_index=True,
    )
    summary = {
        "source": source_name,
        "target": target_name,
        "max_incremental_brier_gain": statistic,
        "p_block_exchangeability": monte_carlo_p(statistic, null.max_gain),
        "source_dimension": source_embedding[0],
        "source_delay": source_embedding[1],
        "target_dimension": target_embedding[0],
        "target_delay": target_embedding[1],
        "gap_samples": gap,
        "sample_step": dt,
        "nominal_block_time": config.block_size * dt,
        "block_size_unit": "retained valid source observations",
        "intervals": intervals,
        "surrogates": config.surrogates,
        "minimum_p": 1 / (config.surrogates + 1),
        "null": "exchangeability of retained-observation source blocks within each split; fixed missing mask",
    }
    return curve, tuning, null, summary
