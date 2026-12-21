"""Categorical transfer entropy as conditional mutual information in bits."""

import math
from collections import Counter

import numpy as np
import pandas as pd

from .validation import positive_int


def transfer_entropy(source, target, *, history=1, horizon=1):
    """I(target[t+h]; source[t] | target[t], ..., target[t-k+1]).

    Discrete labels only; continuous data require explicit scientific discretization.
    The plug-in estimate is biased at finite N; a positive value is not a causal test.
    """
    history = positive_int(history, "history")
    horizon = positive_int(horizon, "horizon")
    source, target = np.asarray(source), np.asarray(target)
    if source.ndim != 1 or target.ndim != 1 or len(source) != len(target):
        raise ValueError("source and target must be 1D and equally long")
    if pd.isna(source).any() or pd.isna(target).any():
        raise ValueError("missing samples must not be compressed")
    if any(x.dtype.kind == "f" for x in (source, target)):
        raise ValueError("discretize continuous values explicitly; use integer or string labels")
    source_labels, target_labels = source.tolist(), target.tolist()
    triples = [
        (
            target_labels[t + horizon],
            source_labels[t],
            tuple(target_labels[t - history + 1 : t + 1]),
        )
        for t in range(history - 1, len(target) - horizon)
    ]
    if not triples:
        raise ValueError("series too short for the requested history and horizon")
    joint = Counter(triples)
    past = Counter(z for _, _, z in triples)
    future_past = Counter((x, z) for x, _, z in triples)
    source_past = Counter((y, z) for _, y, z in triples)
    total = len(triples)
    return float(
        math.fsum(
            count / total * np.log2(count * past[z] / (future_past[x, z] * source_past[y, z]))
            for (x, y, z), count in joint.items()
        )
    )


def _supported_triples(source, target, history, horizon):
    anchors = np.arange(history - 1, len(target) - horizon)
    past = target[anchors[:, None] - np.arange(history)]
    valid = (past >= 0).all(axis=1) & (source[anchors] >= 0) & (target[anchors + horizon] >= 0)
    return source[anchors[valid]], past[valid], target[anchors[valid] + horizon]


def _triples_te(source, past, future):
    triples = [(int(x), int(y), tuple(z)) for x, y, z in zip(future, source, past)]
    if not triples:
        raise ValueError("no complete TE tuples")
    joint = Counter(triples)
    histories = Counter(z for _, _, z in triples)
    future_past = Counter((x, z) for x, _, z in triples)
    source_past = Counter((y, z) for _, y, z in triples)
    terms = sorted(
        count
        / len(triples)
        * float(np.log2(count * histories[z] / (future_past[x, z] * source_past[y, z])))
        for (x, y, z), count in joint.items()
    )
    value = math.fsum(terms)
    return (
        float(value),
        len(triples),
        len(joint),
        float(np.mean([histories[z] == 1 for _, _, z in triples])),
    )


def dense_discrete_te(source, past, future):
    """Same plug-in CMI with dense counts for small alphabets; sparse fallback.

    Intended for repeated prespecified quantization sensitivity experiments.
    Does not discretize observations or change the observation support.
    """
    import math

    arrays = [np.asarray(future), np.asarray(source), *np.asarray(past).T]
    if not len(arrays[0]) or any(len(a) != len(arrays[0]) for a in arrays):
        raise ValueError("nonempty equal-length tuples required")
    codes, sizes = [], []
    for array in arrays:
        if pd.isna(array).any():
            raise ValueError("complete tuples required")
        code, labels = pd.factorize(array, sort=False)
        codes.append(code)
        sizes.append(len(labels))
    if math.prod(sizes) > 2_000_000:
        past_codes = (
            np.column_stack(codes[2:]) if len(codes) > 2 else np.empty((len(codes[0]), 0), int)
        )
        return _triples_te(codes[1], past_codes, codes[0])
    f, s = codes[:2]
    nf, ns = sizes[:2]
    z = np.zeros(len(f), dtype=int)
    for code, size in zip(codes[2:], sizes[2:]):
        z = z * size + code
    joint_id = (z * ns + s) * nf + f
    fp_id, sp_id = z * nf + f, z * ns + s
    joint = np.bincount(joint_id)
    p = np.bincount(z)
    fp, sp = np.bincount(fp_id), np.bincount(sp_id)
    # Evaluate on occupied joint cells only, with their observed weights.
    occupied = np.flatnonzero(joint)
    zc = occupied // (ns * nf)
    sc = occupied // nf % ns
    fc = occupied % nf
    weights = joint[occupied].astype(float)
    ratio = weights * p[zc] / (fp[zc * nf + fc] * sp[zc * ns + sc])
    value = np.sum(weights / len(f) * np.log2(ratio))
    return float(value), len(f), len(occupied), float(np.mean(p[z] == 1))


def te_sensitivity(
    frame, source_name, target_name, *, histories, horizons, block_size, surrogates=99, seed=42
):
    """Skip incomplete tuples at their original times; never compress the clock.

    Max TE over the declared grid is recomputed for each surrogate, controlling
    grid selection within one direction. This is a block-exchangeability test.
    """
    from .categorical import encode_labels
    from .resampling import monte_carlo_p, shuffle_blocks
    from .validation import time_axis

    time_axis(frame.time)
    positive_int(surrogates, "surrogates")
    positive_int(seed, "seed")
    if not histories or not horizons:
        raise ValueError("nonempty histories and horizons required")
    for value in [*histories, *horizons]:
        positive_int(value, "history/horizon")
    if block_size <= max(histories) - 1 + max(horizons):
        raise ValueError("block_size must exceed the largest TE window")
    source = encode_labels(frame[source_name])
    target = encode_labels(frame[target_name])

    def evaluate(x):
        rows = []
        for history in histories:
            for horizon in horizons:
                value, samples, cells, singleton = _triples_te(
                    *_supported_triples(x, target, history, horizon)
                )
                rows.append(
                    {
                        "history": history,
                        "horizon": horizon,
                        "te_bits": value,
                        "valid_tuples": samples,
                        "occupied_joint_cells": cells,
                        "singleton_history_fraction": singleton,
                    }
                )
        return pd.DataFrame(rows)

    observed = evaluate(source)
    rng = np.random.default_rng(seed)
    null = []
    null_curves = []
    for replicate in range(surrogates):
        shuffled, blocks = shuffle_blocks(source, block_size, rng)
        curve = evaluate(shuffled)
        null_curves.append(curve.te_bits.to_numpy())
        null.append(
            {
                "replicate": replicate,
                "max_te_bits": float(curve.te_bits.max()),
                "permutable_blocks": blocks,
            }
        )
    null = pd.DataFrame(null)
    means = np.mean(null_curves, axis=0)
    observed["null_mean_te_bits"] = means
    observed["excess_over_null_bits"] = observed.te_bits - means
    observed["p_grid_max"] = [monte_carlo_p(value, null.max_te_bits) for value in observed.te_bits]
    summary = {
        "source": source_name,
        "target": target_name,
        "max_te_bits": float(observed.te_bits.max()),
        "p_block_exchangeability": monte_carlo_p(float(observed.te_bits.max()), null.max_te_bits),
        "surrogates": surrogates,
        "minimum_p": 1 / (surrogates + 1),
        "null": "retained-observation source blocks exchangeable relative to target; missing mask fixed",
    }
    return observed, null, summary
