"""JSON experiment specifications, outputs and family-wide multiplicity correction."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .categorical import PredictionConfig, categorical_analysis
from .continuous_information import matched_clock_te
from .harmonic_period import harmonic_diagnostic_case
from .information import te_sensitivity
from .io import select_window
from .period import compare_period_windows, period_candidates, period_curve
from .provenance import new_run, write_manifest
from .resampling import holm, monte_carlo_p
from .sensitivity import FACTORS, compare_cases, growth_models, window_diagnostics
from .validation import positive_int

STUDY_KINDS = {
    "period",
    "harmonic-period",
    "categorical",
    "te",
    "matched-te",
    "numeric-ccm",
    "sensitivity",
    "benchmark",
    "continuous-benchmark",
    "ccm-benchmark",
}


def read_spec(path):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or "kind" not in spec:
        raise ValueError("experiment specification requires a kind")
    return spec


def case_path(spec_path, case, frames_dir=None):
    if not case.get("path"):
        return None
    raw = Path(case["path"])
    if frames_dir is not None:
        return (Path(frames_dir) / raw.name).resolve()
    return (Path(spec_path).parent / raw).resolve()


def output_prefix(out, identifier):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier):
        raise ValueError("case id must contain only letters, numbers, underscores and hyphens")
    return out / identifier


def save_tables(prefix, **tables):
    for name, table in tables.items():
        table.to_csv(f"{prefix}_{name}.csv", index=False)


def run_study(spec_path, out, *, frames_dir=None):
    spec_path, out = Path(spec_path), Path(out)
    spec = read_spec(spec_path)
    kind = spec["kind"]
    parameters = spec.get("parameters", {})
    if kind == "benchmark":
        return run_benchmark(spec_path, out, spec)
    if kind == "continuous-benchmark":
        return run_continuous_benchmark(spec_path, out, spec)
    if kind == "ccm-benchmark":
        return run_ccm_benchmark(spec_path, out, spec)
    if kind == "sensitivity":
        return run_sensitivity(spec_path, out, spec, frames_dir=frames_dir)
    if kind not in STUDY_KINDS:
        raise ValueError(f"unknown study kind: {kind}")

    cases = spec.get("inputs", [])
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("unique nonempty input case ids required")
    resolved_paths = []
    for case in cases:
        output_prefix(out, case["id"])
        path = case_path(spec_path, case, frames_dir=frames_dir)
        if path is None or not path.is_file():
            raise ValueError(f"missing input for {case['id']}: {path}")
        resolved_paths.append((case, path))
    new_run(out)
    inputs, summaries = [spec_path], []
    for case, path in resolved_paths:
        inputs.append(path)
        frame = select_window(pd.read_csv(path), **spec.get("window", {}))
        prefix = output_prefix(out, case["id"])
        if kind == "period":
            period_params = {
                k: v for k, v in parameters.items() if k not in {"save_full_curves", "full_range"}
            }
            candidates, summary = compare_period_windows(frame, **period_params)
            tables = {"candidates": candidates, "windows": summary}
            if parameters.get("save_full_curves"):
                lo, hi = parameters.get(
                    "full_range", [period_params["min_period"], period_params["max_period"]]
                )
                state_col = period_params.get("state_column", "state")
                obs_col = period_params.get("observable", "energy")
                full_curves = []
                full_peaks = []
                for m, col in [("recurrence", state_col), ("acf", obs_col), ("fft", obs_col)]:
                    c = period_curve(
                        frame[col].to_numpy(),
                        frame.time,
                        method=m,
                        min_period=lo,
                        max_period=hi,
                        categorical=m == "recurrence",
                    )
                    full_curves.append(c.assign(observable=col))
                    pk = period_candidates(
                        frame[col].to_numpy(),
                        frame.time,
                        method=m,
                        min_period=lo,
                        max_period=hi,
                        categorical=m == "recurrence",
                    )
                    full_peaks.append(pk.assign(observable=col))
                tables["curves"] = pd.concat(full_curves, ignore_index=True)
                tables["full_candidates"] = pd.concat(full_peaks, ignore_index=True)
            save_tables(prefix, **tables)
            re_match = re.search(r"(\d+)", case["id"])
            re_col = (
                {"reynolds": int(case.get("reynolds", re_match.group(1)))}
                if case.get("reynolds") or re_match
                else {}
            )
            summaries.extend(summary.assign(case=case["id"], **re_col).to_dict("records"))
        elif kind == "harmonic-period":
            candidates, spectrum, row = harmonic_diagnostic_case(frame, **parameters)
            save_tables(prefix, candidates=candidates, indicator_spectrum=spectrum)
            re_val = case.get("reynolds")
            base = {"case": case["id"]}
            if re_val is not None:
                base["reynolds"] = int(re_val)
            summaries.append({**base, **row})
        elif kind == "numeric-ccm":
            from .ccm import tuned_convergence

            if any(
                name.startswith("c") and name[1:].isdigit()
                for name in (case["source"], case["target"])
            ):
                raise ValueError("use categorical study for corner codes")
            curve, tuning, summary = tuned_convergence(
                frame, columns=case["source"], target=case["target"], **parameters
            )
            save_tables(prefix, curve=curve, tuning=tuning)
            summaries.append({"case": case["id"], **summary})
        elif kind == "matched-te":
            case_kind = case.get("representation", parameters.get("kind", "continuous"))
            te_params = {k: v for k, v in parameters.items() if k != "kind"}
            directions = [(case["source"], case["target"])]
            if spec.get("both_directions", True):
                directions.append((case["target"], case["source"]))
            for direction, (source, target) in enumerate(directions):
                directed_prefix = Path(f"{prefix}_direction{direction}")
                named_prefix = Path(f"{prefix}_{source}_to_{target}")
                curve, null, summary = matched_clock_te(
                    frame, source, target, kind=case_kind, **te_params
                )
                save_tables(directed_prefix, curve=curve, null=null)
                save_tables(named_prefix, curve=curve)
                summaries.append({"case": case["id"], "direction": direction, **summary})
        else:
            directions = [(case["source"], case["target"])]
            if spec.get("both_directions", True):
                directions.append((case["target"], case["source"]))
            for direction, (source, target) in enumerate(directions):
                directed_prefix = Path(f"{prefix}_direction{direction}")
                named_prefix = Path(f"{prefix}_{source}_to_{target}")
                if kind == "categorical":
                    curve, tuning, null, summary = categorical_analysis(
                        frame, source, target, PredictionConfig(**parameters)
                    )
                    save_tables(directed_prefix, curve=curve, tuning=tuning, null=null)
                    save_tables(named_prefix, curve=curve)
                else:
                    curve, null, summary = te_sensitivity(frame, source, target, **parameters)
                    save_tables(directed_prefix, curve=curve, null=null)
                    save_tables(named_prefix, curve=curve)
                summaries.append({"case": case["id"], "direction": direction, **summary})
    summary = pd.DataFrame(summaries)
    if "p_block_exchangeability" in summary:
        summary["p_holm_family"] = holm(summary.p_block_exchangeability)
        summary["family_size"] = len(summary)
        if "minimum_p" in summary:
            summary["minimum_holm_p"] = np.minimum(1.0, summary.minimum_p * len(summary))
    summary.to_csv(out / "summary.csv", index=False)
    records = json.loads(summary.to_json(orient="records"))
    write_manifest(out, inputs=inputs, settings=spec, results=records)
    return summary


def run_sensitivity(spec_path, out, spec, *, frames_dir=None):
    cases = spec.get("cases", [])
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("unique case ids required")
    duration = float(spec["window_time"])
    if duration <= 0:
        raise ValueError("window_time must be positive")
    for case in cases:
        output_prefix(out, case["id"])
        if not {"id", "reynolds", *FACTORS} <= case.keys():
            raise ValueError(
                "each case needs reynolds, grid_points, solver_dt, threshold, sample_step, initial_condition"
            )
    growth_ids = set(spec.get("growth_case_ids", []))
    for case in cases:
        if case["id"] in growth_ids:
            path = case_path(spec_path, case, frames_dir=frames_dir)
            if path is None or not path.is_file():
                raise ValueError(f"missing growth baseline input for {case['id']}: {path}")
    new_run(out)
    inputs, statuses, outputs = [spec_path], [], {}
    for case in cases:
        path = case_path(spec_path, case, frames_dir=frames_dir)
        if path is None or not path.is_file():
            statuses.append({**case, "status": "requires_external_data"})
            continue
        frame = select_window(pd.read_csv(path), **spec.get("window", {}))
        stride = positive_int(case.get("stride", 1), "stride")
        frame = frame.iloc[::stride].reset_index(drop=True)
        samples = round(duration / case["sample_step"])
        if abs(samples * case["sample_step"] - duration) > 1e-8:
            raise ValueError("window_time must be an integer multiple of every sample_step")
        outputs[case["id"]] = window_diagnostics(
            frame, window_samples=samples, sample_step=case["sample_step"], error_policy="skip"
        )
        save_tables(output_prefix(out, case["id"]), **outputs[case["id"]])
        inputs.append(path)
        statuses.append(
            {**case, "status": "evaluated", "full_windows": len(outputs[case["id"]]["windows"])}
        )
    compare_cases(cases, outputs).to_csv(out / "controlled_comparisons.csv", index=False)
    growth_ids = spec.get("growth_case_ids", [])
    if growth_ids:
        selected = [c for c in cases if c["id"] in growth_ids]
        if len(selected) != len(growth_ids) or any(c["id"] not in outputs for c in selected):
            raise ValueError("growth cases must all be present and evaluated")
        if any(len({str(c[factor]) for c in selected}) != 1 for factor in FACTORS):
            raise ValueError(
                "growth cases must use identical numerical/threshold/initial-condition settings"
            )
        windows = pd.concat(
            [outputs[c["id"]]["windows"].assign(reynolds=c["reynolds"]) for c in selected]
        )
        models, predictions = growth_models(windows)
        save_tables(out / "growth", models=models, predictions=predictions)
    status = pd.DataFrame(statuses)
    status.to_csv(out / "case_status.csv", index=False)
    write_manifest(
        out, inputs=inputs, settings=spec, results=json.loads(status.to_json(orient="records"))
    )
    return status


def run_benchmark(spec_path, out, spec):
    from .benchmarks import KINDS, benchmark_series

    parameters = spec.get("parameters", {})
    config = PredictionConfig(**parameters)
    config.validate()
    new_run(out)
    inputs, rows = [spec_path], []
    for replicate_seed in spec.get("data_seeds", [42]):
        for kind in KINDS:
            frame = benchmark_series(kind, samples=spec.get("samples", 2400), seed=replicate_seed)
            path = out / f"{kind}_{replicate_seed}_input.csv"
            frame.to_csv(path, index=False)
            inputs.append(path)
            for source, target in [("x", "y"), ("y", "x")]:
                prefix = out / f"{kind}_{replicate_seed}_{source}_to_{target}"
                curve, tuning, null, summary = categorical_analysis(frame, source, target, config)
                save_tables(prefix, curve=curve, tuning=tuning, null=null)
                rows.append({"model": kind, "data_seed": replicate_seed, **summary})
    results = pd.DataFrame(rows)
    results["p_holm_family"] = holm(results.p_block_exchangeability)
    results.to_csv(out / "summary.csv", index=False)
    write_manifest(
        out,
        inputs=inputs,
        settings={**spec, "resolved_parameters": asdict(config)},
        results=json.loads(results.to_json(orient="records")),
    )
    return results


def run_continuous_benchmark(spec_path, out, spec):
    from .benchmarks import CONTINUOUS_KINDS, continuous_te_series
    from .continuous_information import (
        conditional_information,
        shuffle_continuous_blocks,
        te_tuples,
    )

    params = spec.get("parameters", {})
    samples = params.get("samples", 1800)
    surrogates = params.get("surrogates", 99)
    history = params.get("history", 2)
    delay = params.get("delay", 1)
    horizon = params.get("horizon", 1)
    neighbors = params.get("neighbors", 8)
    exclusion = params.get("exclusion", 3)
    block_size = params.get("block_size", 50)
    seeds = spec.get("data_seeds", [0, 1, 2])

    new_run(out)
    rows = []
    for seed in seeds:
        for kind in CONTINUOUS_KINDS:
            frame = continuous_te_series(kind, samples=samples, seed=seed)
            x, y = frame.x.to_numpy(float), frame.y.to_numpy(float)
            for direction, a, b in [("x_to_y", x, y), ("y_to_x", y, x)]:
                a_std = (a - a.mean()) / a.std()
                b_std = (b - b.mean()) / b.std()

                def estimate(v, target_arr=b_std):
                    u, w, z, anchors = te_tuples(
                        v, target_arr, history=history, delay=delay, horizon=horizon
                    )
                    return conditional_information(
                        u, w, z, neighbors=neighbors, anchors=anchors, exclusion=exclusion
                    )

                val = estimate(a_std)
                rng = np.random.default_rng(seed + 10000)
                null = [
                    estimate(shuffle_continuous_blocks(a_std, block_size, rng)[0])
                    for _ in range(surrogates)
                ]
                rows.append(
                    {
                        "model": kind,
                        "seed": seed,
                        "direction": direction,
                        "te_bits": val,
                        "null_mean": float(np.mean(null)),
                        "p": monte_carlo_p(val, null),
                    }
                )
    replicates = pd.DataFrame(rows)
    replicates["reject_005"] = replicates.p <= 0.05
    replicates.to_csv(out / "replicates.csv", index=False)
    summary = (
        replicates.groupby(["model", "direction"])
        .agg(
            mean_te_bits=("te_bits", "mean"),
            reject_rate=("reject_005", "mean"),
            replicates=("seed", "count"),
        )
        .reset_index()
    )
    summary.to_csv(out / "summary.csv", index=False)
    write_manifest(
        out,
        inputs=[spec_path],
        settings=spec,
        results=json.loads(summary.to_json(orient="records")),
    )
    return summary


def run_ccm_benchmark(spec_path, out, spec):
    from .benchmarks import CONTINUOUS_KINDS, coupled_logistic_series
    from .ccm import convergence

    params = spec.get("parameters", {})
    seeds = spec.get("data_seeds", [11, 22, 33])
    new_run(out)
    inputs, tables = [spec_path], []
    for seed in seeds:
        for kind in CONTINUOUS_KINDS:
            frame = coupled_logistic_series(kind, samples=spec.get("samples", 1000), seed=seed)
            in_path = out / f"{kind}_{seed}_input.csv"
            frame.to_csv(in_path, index=False)
            inputs.append(in_path)
            curve = convergence(
                frame,
                columns="x",
                target="y",
                dimension=params.get("dimension", 3),
                delay=params.get("delay", 1),
                library_sizes=params.get("library_sizes", [100, 300, 600]),
                samples=params.get("samples", 30),
                seeds=params.get("seeds", [42, 43, 44]),
                horizons=params.get("horizons", [-2, 0, 2]),
                exclusion_radius=params.get("exclusion_radius", 10),
            ).assign(model=kind, data_seed=seed)
            curve.to_csv(out / f"{kind}_{seed}_curve.csv", index=False)
            tables.append(curve)
    all_curves = pd.concat(tables, ignore_index=True)
    all_curves.to_csv(out / "curves.csv", index=False)
    summary = (
        all_curves.groupby(["model", "manifold", "reconstructed", "target_horizon", "library_size"])
        .rho.agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(out / "summary.csv", index=False)
    write_manifest(
        out,
        inputs=inputs,
        settings=spec,
        results=json.loads(summary.to_json(orient="records")),
    )
    return summary
