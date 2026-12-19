"""Transition graphs with an explicit policy for skipped COT errors."""

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from .io import OBSERVABLES
from .validation import positive_int, time_axis


@dataclass
class GraphResult:
    frames: pd.DataFrame
    runs: pd.DataFrame
    nodes: pd.DataFrame
    graph: nx.DiGraph


def build_graph(frame, *, sample_step, min_run_samples=1, mode="jump", error_policy="skip"):
    """mode='jump' counts state changes; mode='sample' includes self-transitions.

    State strings are node IDs, consistent across Reynolds numbers and input order.
    exposure_time uses left-held intervals only where the next timestamp is adjacent;
    the final sample has zero observed exposure. sample_count includes that sample.
    skip joins the valid observations surrounding COT errors, as requested by the
    dataset owner. Physical timestamp gaps and rejected short runs remain barriers.
    sample mode always requires adjacent timestamps (a fixed-time Markov chain).
    """
    positive_int(min_run_samples, "min_run_samples")
    if mode not in {"jump", "sample"}:
        raise ValueError("mode must be jump or sample")
    if error_policy not in {"skip", "break"}:
        raise ValueError("error_policy must be skip or break")
    if not np.isfinite(sample_step) or sample_step <= 0:
        raise ValueError("sample_step must be positive")
    time, _ = time_axis(frame.time, uniform=False)
    grid_steps = np.diff(time) / sample_step
    if np.any(grid_steps < 1 - 1e-6) or not np.allclose(
        grid_steps, np.round(grid_steps), atol=1e-6, rtol=0
    ):
        raise ValueError("timestamps do not lie on the requested sampling grid")
    adjacent = np.r_[False, np.isclose(np.diff(time), sample_step, rtol=1e-6, atol=1e-9)]
    result = frame.copy()
    valid = result.state.notna().to_numpy()
    states = result.state.fillna("").to_numpy()
    positions = np.flatnonzero(valid)
    # Missing timestamps are distinct from explicit error records on the grid.
    segments = np.cumsum(~adjacent)
    connected = np.zeros(len(positions), dtype=bool)
    if len(positions) > 1:
        connected[1:] = segments[positions[1:]] == segments[positions[:-1]]
        if error_policy == "break" or mode == "sample":
            connected[1:] &= np.diff(positions) == 1
    starts = ~connected | (states[positions] != np.roll(states[positions], 1))
    run_ids = np.full(len(frame), -1, dtype=int)
    run_ids[positions] = np.cumsum(starts) - 1
    result["run_id"] = run_ids
    result["exposure_time"] = np.r_[np.diff(time) * adjacent[1:], 0.0]
    records = []
    for run_id, group in result.loc[valid].groupby("run_id", sort=False):
        records.append(
            {
                "run_id": int(run_id),
                "state": group.state.iloc[0],
                "time_start": group.time.iloc[0],
                "time_last": group.time.iloc[-1],
                "sample_count": len(group),
                "exposure_time": group.exposure_time.sum(),
                "included": len(group) >= min_run_samples,
            }
        )
    runs = pd.DataFrame(
        records,
        columns=[
            "run_id",
            "state",
            "time_start",
            "time_last",
            "sample_count",
            "exposure_time",
            "included",
        ],
    )
    included_ids = set(runs.loc[runs.included.astype(bool), "run_id"])
    included = valid & result.run_id.isin(included_ids).to_numpy()
    result["included"] = included
    result["node_id"] = result.state.where(included)
    graph = nx.DiGraph(mode=mode, sample_step=float(sample_step), error_policy=error_policy)
    node_records = []
    for state, group in result.loc[included].groupby("state", sort=True):
        attrs = {
            "label": state,
            "sample_count": len(group),
            "visits": int(group.run_id.nunique()),
            "exposure_time": float(group.exposure_time.sum()),
        }
        for name in OBSERVABLES:
            if name in group:
                attrs[f"{name}_count"] = int(group[name].notna().sum())
                if group[name].notna().any():
                    attrs[f"{name}_mean"] = float(group[name].mean())
        graph.add_node(state, **attrs)
        node_records.append({"node_id": state, **attrs})
    for k in range(1, len(positions)):
        left, right = positions[k - 1], positions[k]
        if not (connected[k] and included[left] and included[right]):
            continue
        source, target = states[left], states[right]
        if mode == "jump" and source == target:
            continue
        previous = graph.get_edge_data(source, target, {})
        skipped = int(right - left - 1)
        graph.add_edge(
            source,
            target,
            weight=previous.get("weight", 0) + 1,
            skipped_error_frames=previous.get("skipped_error_frames", 0) + skipped,
            skip_transitions=previous.get("skip_transitions", 0) + int(skipped > 0),
        )
    nodes = pd.DataFrame(
        node_records,
        columns=list(node_records[0])
        if node_records
        else ["node_id", "label", "sample_count", "visits", "exposure_time"],
    )
    return GraphResult(result, runs, nodes, graph)


def entropy(counts):
    counts = np.asarray(counts, dtype=float)
    positive = counts[counts > 0]
    if not len(positive):
        return 0.0
    p = positive / positive.sum()
    return float(-np.sum(p * np.log2(p)))


def graph_metrics(graph):
    """Descriptive, pre-specified metrics; no target-Re feature selection."""
    weights = nx.to_numpy_array(graph, weight="weight")
    departures = weights.sum(axis=1)
    total = departures.sum()
    conditional = sum(count * entropy(row) for count, row in zip(departures, weights))
    return {
        "nodes": len(graph),
        "edges": graph.number_of_edges(),
        "transitions": float(total),
        "skip_transitions": sum(d.get("skip_transitions", 0) for _, _, d in graph.edges(data=True)),
        "occupancy_entropy_bits": entropy(
            [d.get("sample_count", 0) for _, d in graph.nodes(data=True)]
        ),
        "conditional_entropy_bits": float(conditional / total) if total else None,
        "strong_components": nx.number_strongly_connected_components(graph),
    }


def transition_spectrum(graph):
    """Eigenvalues of row-normalized counts, only when every row is observed.

    Missing rows are not silently turned into absorbing states or zero-probability rows.
    """
    matrix = nx.to_numpy_array(graph, weight="weight")
    row_sums = matrix.sum(axis=1)
    if not len(matrix) or np.any(row_sums == 0):
        raise ValueError(
            "transition spectrum undefined: at least one state has no observed departure"
        )
    values = np.linalg.eigvals(matrix / row_sums[:, None])
    values = values[np.argsort(-np.abs(values))]
    return pd.DataFrame(
        {
            "real": values.real,
            "imag": values.imag,
            "modulus": np.abs(values),
            "angle_cycles": np.angle(values) / (2 * np.pi),
        }
    )
