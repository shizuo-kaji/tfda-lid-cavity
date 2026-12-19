"""Command-line entry points; each analysis invocation creates a new output directory."""

import argparse
import functools
import http.server
import json
import webbrowser
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from .cot import DEFAULT_CENTERS, annotate
from .graph import build_graph, graph_metrics, transition_spectrum
from .io import discover_sources, find_energy, merge_energy, read_cots, select_window
from .period import period_candidates
from .provenance import new_run, write_manifest


def _default_docs_dir() -> Path:
    candidate = Path(__file__).resolve().parents[2] / "docs"
    return candidate if candidate.is_dir() else Path("docs")


def parser():
    root = argparse.ArgumentParser(prog="lid-cavity", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    graph = commands.add_parser("graph", help="TSV/TSV.GZ to annotated frames and transition graph")
    graph.add_argument("input", type=Path)
    graph.add_argument("--re", type=int, nargs="+", dest="reynolds")
    graph.add_argument("--energy-dir", type=Path)
    graph.add_argument("--centers", type=Path, help="JSON array of fixed reference centres")
    graph.add_argument("--sample-step", type=float, required=True)
    graph.add_argument("--energy-tolerance", type=float, default=1e-7)
    graph.add_argument("--reduce", action="store_true", help="explicit legacy COT simplification")
    graph.add_argument("--min-run-samples", type=int, default=1)
    graph.add_argument("--mode", choices=["jump", "sample"], default="jump")
    graph.add_argument("--error-policy", choices=["skip", "break"], default="skip")

    period = commands.add_parser("period", help="period candidates on a complete CSV window")
    period.add_argument("input", type=Path)
    period.add_argument("--columns", nargs="+", required=True)
    period.add_argument("--method", choices=["recurrence", "acf", "fft"], required=True)
    period.add_argument(
        "--categorical", action="store_true", help="mark integer codes as nominal labels"
    )
    period.add_argument("--min-period", type=float)
    period.add_argument("--max-period", type=float)

    harmonic = commands.add_parser(
        "harmonic", help="COT indicator spectrum and held-out harmonic phase-template diagnostics"
    )
    harmonic.add_argument("input", type=Path)
    harmonic.add_argument("--state-column", default="state")
    harmonic.add_argument("--train-samples", type=int, required=True)
    harmonic.add_argument("--harmonics", type=int, default=6)
    harmonic.add_argument("--min-period", type=float, default=2.0)
    harmonic.add_argument("--max-period", type=float, default=24.0)

    ccm = commands.add_parser("ccm", help="numeric CCM convergence and signed lag diagnostics")
    ccm.add_argument("input", type=Path)
    ccm.add_argument("--columns", required=True)
    ccm.add_argument("--target", required=True)
    ccm.add_argument("--dimension", type=int, required=True)
    ccm.add_argument("--delay", type=int, required=True)
    ccm.add_argument("--library-sizes", nargs="+", type=int, required=True)
    ccm.add_argument("--samples", type=int, default=100)
    ccm.add_argument("--seeds", nargs="+", type=int, default=[42])
    ccm.add_argument("--horizons", nargs="+", type=int, default=[0])
    ccm.add_argument("--exclusion-radius", type=int)
    ccm.add_argument(
        "--allow-ordinal-corners",
        action="store_true",
        help="exploratory only: acknowledge arbitrary distances between corner codes",
    )

    for command in (graph, period, harmonic, ccm):
        command.add_argument(
            "--out", type=Path, required=True, help="new directory; never overwrite"
        )
        command.add_argument("--start", type=float)
        command.add_argument("--end", type=float, help="exclusive upper time bound")

    study = commands.add_parser("study", help="run a reproducible JSON experiment specification")
    study.add_argument("spec", type=Path)
    study.add_argument("--out", type=Path, required=True)

    synthetic = commands.add_parser(
        "synthetic", help="generate deterministic synthetic COT and energy TSV benchmarks"
    )
    synthetic.add_argument("--re", type=int, nargs="+", default=[14000, 15000, 16000])
    synthetic.add_argument("--samples", type=int, default=2000)
    synthetic.add_argument("--sample-step", type=float, default=0.01)
    synthetic.add_argument("--error-rate", type=float, default=0.012)
    synthetic.add_argument("--seed", type=int, default=42)
    synthetic.add_argument("--out", type=Path, required=True)

    simulate = commands.add_parser(
        "simulate",
        help="run 2D incompressible lid-driven cavity Navier-Stokes simulation and extract COTs",
    )
    simulate.add_argument("--re", type=int, default=5000, dest="reynolds")
    simulate.add_argument("--grid", type=int, default=65, dest="grid_points")
    simulate.add_argument("--duration", type=float, default=20.0)
    simulate.add_argument("--sample-step", type=float, default=0.02)
    simulate.add_argument("--psi-threshold", type=float, default=2e-5)
    simulate.add_argument("--no-spinup", action="store_true", help="start directly from rest")
    simulate.add_argument("--no-perturb", action="store_true", help="omit initial vortex impulse")
    simulate.add_argument("--plot", action="store_true", help="render streamline/vorticity figures")
    simulate.add_argument("--out", type=Path, required=True)

    plot = commands.add_parser("plot", help="render diagnostic figures from completed run tables")
    plot.add_argument(
        "kind",
        choices=["period", "harmonic", "spectra", "dependence", "flow"],
        help="figure family",
    )
    plot.add_argument("run_dir", type=Path, help="primary completed run directory")
    plot.add_argument(
        "--secondary-dir",
        type=Path,
        help="frames directory (for spectra) or CCM directory (for dependence)",
    )
    plot.add_argument("--re", type=int, nargs="+", dest="reynolds")
    plot.add_argument("--out", type=Path, required=True)

    flip = commands.add_parser(
        "flip-svg", help="toggle Gephi SVG arc sweep flags and reflect matching arrowheads"
    )
    flip.add_argument("input", type=Path)
    flip.add_argument("output", type=Path)
    flip.add_argument("pairs", nargs="+", help="edge tokens such as 04 or 12-15")

    serve = commands.add_parser("serve", help="serve the interactive Web Demo locally over HTTP")
    serve.add_argument("--dir", type=Path, default=_default_docs_dir())
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--open", action="store_true", help="open URL in default web browser")
    return root


def run_graph(args):
    groups = discover_sources(args.input)
    if args.reynolds:
        missing = set(args.reynolds) - groups.keys()
        if missing:
            raise ValueError(f"missing requested Reynolds numbers: {sorted(missing)}")
        groups = {re: groups[re] for re in sorted(set(args.reynolds))}
    centers = (
        json.loads(args.centers.read_text(encoding="utf-8")) if args.centers else DEFAULT_CENTERS
    )
    out = new_run(args.out)
    inputs, summaries = [], []
    if args.centers:
        inputs.append(args.centers)
    for reynolds, paths in groups.items():
        frame = read_cots(paths, start=args.start, end=args.end)
        energy = find_energy(args.energy_dir or args.input / "energy", reynolds)
        frame = merge_energy(frame, energy, tolerance=args.energy_tolerance)
        frame = annotate(frame, centers=centers, reduce=args.reduce)
        result = build_graph(
            frame,
            sample_step=args.sample_step,
            min_run_samples=args.min_run_samples,
            mode=args.mode,
            error_policy=args.error_policy,
        )
        prefix = out / str(reynolds)
        result.frames.to_csv(f"{prefix}_frames.csv", index=False)
        result.runs.to_csv(f"{prefix}_runs.csv", index=False)
        result.nodes.to_csv(f"{prefix}_nodes.csv", index=False)
        nx.write_gexf(result.graph, f"{prefix}.gexf")
        spectrum_status = "ok"
        try:
            transition_spectrum(result.graph).to_csv(f"{prefix}_spectrum.csv", index=False)
        except ValueError as exc:
            spectrum_status = str(exc)
        summary = {
            "reynolds": reynolds,
            "frames": len(frame),
            "invalid_frames": int(frame.state.isna().sum()),
            "excluded_valid_frames": int((frame.state.notna() & ~result.frames.included).sum()),
            "missing_energy_frames": int(frame.energy.isna().sum()),
            "time_start": float(frame.time.iloc[0]),
            "time_last": float(frame.time.iloc[-1]),
            "spectrum_status": spectrum_status,
            **graph_metrics(result.graph),
        }
        inputs.extend(paths)
        if energy:
            inputs.append(energy)
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False))
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    settings = {**vars(args), "resolved_centers": np.asarray(centers).tolist()}
    write_manifest(out, inputs=inputs, settings=settings, results=summaries)


def run_series(args):
    frame = select_window(pd.read_csv(args.input), start=args.start, end=args.end)
    if args.command == "period":
        data = frame[args.columns]
        categorical = args.categorical or any(
            not pd.api.types.is_numeric_dtype(data[c]) for c in data
        )
        if any(c.startswith("c") and c[1:].isdigit() for c in args.columns):
            categorical = True
        result = period_candidates(
            data.to_numpy(),
            frame.time,
            method=args.method,
            min_period=args.min_period,
            max_period=args.max_period,
            categorical=categorical,
        )
        out = new_run(args.out)
        result.to_csv(out / "period.csv", index=False)
        rows_count = len(result)
    elif args.command == "harmonic":
        from .harmonic_period import harmonic_diagnostic_case

        candidates, spectrum, summary_row = harmonic_diagnostic_case(
            frame,
            state_column=args.state_column,
            train_samples=args.train_samples,
            harmonics=args.harmonics,
            min_period=args.min_period,
            max_period=args.max_period,
        )
        out = new_run(args.out)
        candidates.to_csv(out / "candidates.csv", index=False)
        spectrum.to_csv(out / "indicator_spectrum.csv", index=False)
        pd.DataFrame([summary_row]).to_csv(out / "summary.csv", index=False)
        rows_count = len(candidates)
    else:
        from .ccm import convergence

        if (
            any(c.startswith("c") and c[1:].isdigit() for c in (args.columns, args.target))
            and not args.allow_ordinal_corners
        ):
            raise ValueError(
                "corner codes are nominal; use --allow-ordinal-corners only for exploratory sensitivity checks"
            )
        result = convergence(
            frame,
            columns=args.columns,
            target=args.target,
            dimension=args.dimension,
            delay=args.delay,
            library_sizes=args.library_sizes,
            samples=args.samples,
            seeds=args.seeds,
            horizons=args.horizons,
            exclusion_radius=args.exclusion_radius,
        )
        out = new_run(args.out)
        result.to_csv(out / "ccm.csv", index=False)
        rows_count = len(result)
    summary = {
        "data_points": len(frame),
        "time_start": float(frame.time.iloc[0]),
        "time_last": float(frame.time.iloc[-1]),
        "result_rows": rows_count,
    }
    write_manifest(out, inputs=[args.input], settings=vars(args), results=summary)
    print(json.dumps(summary))


def run_synthetic(args):
    from .benchmarks import synthetic_cot_raw

    out = new_run(args.out)
    energy_dir = out / "energy"
    energy_dir.mkdir()
    generated = []
    for idx, re in enumerate(sorted(set(args.re))):
        cot_df, en_df = synthetic_cot_raw(
            re,
            samples=args.samples,
            sample_step=args.sample_step,
            error_rate=args.error_rate,
            seed=args.seed + idx,
        )
        cot_path = out / f"Re_{re}_synthetic.tsv"
        en_path = energy_dir / f"energy_synthetic_Re{re}.dat.tsv"
        cot_df.to_csv(cot_path, sep="\t", index=False)
        en_df.to_csv(en_path, sep="\t", index=False, header=False)
        generated.append({"reynolds": re, "samples": len(cot_df), "cot_file": cot_path.name})
    write_manifest(out, inputs=[], settings=vars(args), results=generated)
    print(json.dumps({"generated": generated}))


def run_plot(args):
    from .plotting import (
        plot_dependence_comparison,
        plot_flow_simulation,
        plot_harmonic_diagnostics,
        plot_matched_spectra,
        plot_period_profiles,
    )

    if args.kind == "period":
        saved = plot_period_profiles(args.run_dir, args.out, reynolds=args.reynolds)
    elif args.kind == "harmonic":
        saved = plot_harmonic_diagnostics(args.run_dir, args.out)
    elif args.kind == "flow":
        saved = plot_flow_simulation(args.run_dir, args.out)
    elif args.kind == "spectra":
        if args.secondary_dir is None:
            raise ValueError("--secondary-dir <frames_dir> is required for 'spectra'")
        saved = plot_matched_spectra(
            args.run_dir, args.secondary_dir, args.out, reynolds=args.reynolds
        )
    else:
        if args.secondary_dir is None:
            raise ValueError("--secondary-dir <ccm_dir> is required for 'dependence'")
        saved = plot_dependence_comparison(
            args.run_dir, args.secondary_dir, args.out, reynolds=args.reynolds
        )
    print(json.dumps({"saved": [str(p) for p in saved]}))


def run_simulate_cli(args):
    from .simulation import run_cavity_simulation

    summary = run_cavity_simulation(
        args.out,
        reynolds=args.reynolds,
        grid_points=args.grid_points,
        duration=args.duration,
        sample_step=args.sample_step,
        spinup=not args.no_spinup,
        perturb=not args.no_perturb,
        psi_threshold=args.psi_threshold,
    )
    if args.plot:
        from .plotting import plot_flow_simulation

        saved = plot_flow_simulation(args.out, args.out)
        summary["figures"] = [p.name for p in saved]
    print(json.dumps(summary, ensure_ascii=False))


def run_serve(args):
    docs_dir = args.dir.resolve()
    if not (docs_dir / "index.html").is_file():
        raise ValueError(f"no index.html found under {docs_dir}")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(docs_dir))
    url = f"http://{args.host}:{args.port}/"
    with http.server.ThreadingHTTPServer((args.host, args.port), handler) as httpd:
        print(f"Serving {docs_dir} at {url} (Ctrl+C to stop)")
        if args.open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


def main(argv=None):
    command_parser = parser()
    args = command_parser.parse_args(argv)
    try:
        if args.command == "study":
            from .study import run_study

            result = run_study(args.spec, args.out)
            print(f"Saved {len(result)} summary rows to {args.out}")
        elif args.command == "graph":
            run_graph(args)
        elif args.command in {"period", "harmonic", "ccm"}:
            run_series(args)
        elif args.command == "synthetic":
            run_synthetic(args)
        elif args.command == "simulate":
            run_simulate_cli(args)
        elif args.command == "plot":
            run_plot(args)
        elif args.command == "flip-svg":
            from .gephi_svg import flip_gephi_svg_arcs

            stats = flip_gephi_svg_arcs(args.input, args.output, args.pairs)
            print(json.dumps(stats))
        elif args.command == "serve":
            run_serve(args)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        command_parser.exit(2, f"error: {exc}\n")
