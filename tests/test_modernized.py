import importlib.util
import json
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from lid_cavity.benchmarks import (
    continuous_te_series,
    coupled_logistic_series,
    synthetic_cot_raw,
)
from lid_cavity.cli import main
from lid_cavity.continuous_information import conditional_information, matched_clock_te
from lid_cavity.gephi_svg import flip_gephi_svg_arcs, normalise_pair_token, prefix_from
from lid_cavity.graph import build_graph, dwell_time_summary, transition_js_divergence
from lid_cavity.information import dense_discrete_te, te_sensitivity
from lid_cavity.io import discover_sources, find_energy
from lid_cavity.markov import jump_chain_memory
from lid_cavity.period import period_curve
from lid_cavity.resampling import exact_block_permutations, exact_permutation_p
from lid_cavity.simulation import CavityFlowSolver, extract_flow_topology, nearest_corner_index
from lid_cavity.study import case_path, read_spec, run_study

REPO_ROOT = Path(__file__).resolve().parents[1]


class ModernizedPackageTests(unittest.TestCase):
    def test_bundled_gzip_data_discovery_and_graph_cli(self):
        data_dir = REPO_ROOT / "data"
        groups = discover_sources(data_dir)
        self.assertEqual(sorted(groups.keys()), [14000, 15000, 15300, 15400, 15500, 16000])
        for re_val, files in groups.items():
            self.assertEqual(len(files), 2)
            self.assertIsNotNone(find_energy(data_dir / "energy", re_val))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "g14000"
            main(
                [
                    "graph",
                    str(data_dir),
                    "--re",
                    "14000",
                    "--sample-step",
                    "0.01",
                    "--start",
                    "5000.01",
                    "--end",
                    "5005.01",
                    "--out",
                    str(out),
                ]
            )
            summary = pd.read_csv(out / "summary.csv")
            self.assertEqual(len(summary), 1)
            self.assertEqual(int(summary.frames.iloc[0]), 500)
            self.assertEqual(int(summary.missing_energy_frames.iloc[0]), 0)

    def test_synthetic_cli_and_harmonic_study(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            syn_dir = root / "syn"
            main(
                [
                    "synthetic",
                    "--re",
                    "14000",
                    "15300",
                    "--samples",
                    "3000",
                    "--out",
                    str(syn_dir),
                ]
            )
            g_dir = root / "graphs"
            main(["graph", str(syn_dir), "--sample-step", "0.01", "--out", str(g_dir)])

            h_single = root / "harm_single"
            main(
                [
                    "harmonic",
                    str(g_dir / "14000_frames.csv"),
                    "--train-samples",
                    "1500",
                    "--max-period",
                    "10.0",
                    "--out",
                    str(h_single),
                ]
            )
            self.assertTrue((h_single / "candidates.csv").is_file())
            self.assertTrue((h_single / "indicator_spectrum.csv").is_file())

            spec_path = root / "harm_spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "kind": "harmonic-period",
                        "parameters": {
                            "train_samples": 1500,
                            "harmonics": 4,
                            "sensitivity_harmonics": [2, 6],
                            "min_period": 2.0,
                            "max_period": 10.0,
                        },
                        "inputs": [
                            {
                                "id": "Re14000",
                                "reynolds": 14000,
                                "path": str(g_dir / "14000_frames.csv"),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            study_out = root / "harm_study"
            res = run_study(spec_path, study_out)
            self.assertEqual(len(res), 1)
            self.assertGreater(float(res.carrier_test_skill.iloc[0]), 0.3)

            if importlib.util.find_spec("matplotlib"):
                plot_out = root / "plots"
                main(["plot", "harmonic", str(study_out), "--out", str(plot_out)])
                self.assertTrue((plot_out / "harmonic_diagnostics.svg").is_file())

    def test_exact_four_block_permutations_and_matched_te(self):
        arr = np.array([0, 1, 2, 3, -1, 1, 0, 3, 2], dtype=int)
        perms, n_blocks = exact_block_permutations(arr, block_size=2)
        self.assertEqual(n_blocks, 4)
        self.assertEqual(len(perms), 24)
        for p in perms:
            self.assertEqual(p[4], -1)
        self.assertAlmostEqual(exact_permutation_p(1.0, np.linspace(0.0, 1.0, 24)), 1.0 / 24.0)

        cot_df, en_df = synthetic_cot_raw(14000, samples=800, seed=7)
        frame = pd.DataFrame(
            {
                "time": cot_df.time,
                "c0": np.arange(800) % 3,
                "c1": np.roll(np.arange(800) % 3, 2),
                "energy": en_df.energy,
                "enstrophy": en_df.enstrophy,
            }
        )
        curve, null_df, summary = matched_clock_te(
            frame,
            "energy",
            "enstrophy",
            kind="continuous",
            history=2,
            delay=2,
            horizons=(1, 3),
            neighbors=6,
            exclusion=3,
            block_size=40,
            gap=20,
            exact_max_blocks=4,
        )
        self.assertEqual(len(curve), 2)
        self.assertEqual(len(null_df), 24)
        self.assertEqual(summary["test_reference"], "exact_all_24_block_permutations")

    def test_continuous_and_logistic_benchmarks(self):
        ar_df = continuous_te_series("one_way", samples=300, seed=5)
        log_df = coupled_logistic_series("two_way", samples=300, seed=5)
        self.assertEqual(len(ar_df), 300)
        self.assertEqual(len(log_df), 300)
        self.assertTrue(np.isfinite(ar_df[["x", "y"]].to_numpy()).all())
        self.assertTrue(np.isfinite(log_df[["x", "y"]].to_numpy()).all())

    def test_gephi_svg_flip_and_prefix(self):
        self.assertEqual(normalise_pair_token("04"), ("0", "4"))
        self.assertEqual(normalise_pair_token("12-15"), ("12", "15"))
        self.assertEqual(
            prefix_from(path="Re_20000/02", index=0, spec="m202407"), "Re_20000_t5100.01"
        )

        svg_src = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<svg xmlns="http://www.w3.org/2000/svg">'
            '<g id="edges"><path class="id_12 id_15" d="M 0,0 A 10,10 0,0 1,20,0"/></g>'
            '<g id="arrows"><polyline class="id_12 id_15" points="20,0 16,3 16,-3"/></g>'
            "</svg>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            in_p = Path(tmp) / "in.svg"
            out_p = Path(tmp) / "out.svg"
            in_p.write_text(svg_src, encoding="utf-8")
            stats = flip_gephi_svg_arcs(in_p, out_p, ["12-15"])
            self.assertEqual(stats["flipped_paths"], 1)
            self.assertEqual(stats["adjusted_arrows"], 1)
            self.assertIn("0,20,0", out_p.read_text(encoding="utf-8"))

    def test_public_repo_hygiene_citation_and_web_assets(self):
        for rel in [
            "LICENSE",
            "CITATION.cff",
            "README.md",
            "docs/.nojekyll",
            "docs/index.html",
            "docs/assets/scheme.svg",
            "docs/js/fluid.js",
            "docs/data/summary_25re.json",
            "docs/data/trajectories_25re.json",
        ]:
            self.assertTrue((REPO_ROOT / rel).is_file(), f"missing required asset: {rel}")

        ET.parse(REPO_ROOT / "docs/assets/scheme.svg")
        summary = json.loads(
            (REPO_ROOT / "docs/data/summary_25re.json").read_text(encoding="utf-8")
        )
        traj = json.loads(
            (REPO_ROOT / "docs/data/trajectories_25re.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(summary["reynolds_list"]), 25)
        self.assertEqual(len(traj), 25)

        cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("2502.00664", cff)
        self.assertIn("2502.00664", readme)

        win_home = "[A-Z]:" + r"\\Users\\"
        unix_home = "/" + "Users" + "/[A-Za-z0-9_.-]+/"
        ms_tex = "jfm-lid" + "_rev2" + r"\.tex"
        forbidden_pattern = re.compile(f"({win_home}|{unix_home}|{ms_tex})", re.IGNORECASE)
        self_path = Path(__file__).resolve()
        for path in REPO_ROOT.rglob("*"):
            rel_parts = path.relative_to(REPO_ROOT).parts
            if any(
                part in {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}
                or part.startswith(".venv")
                or part.endswith(".egg-info")
                for part in rel_parts
            ):
                continue
            if not path.is_file() or path.resolve() == self_path or path.suffix in {".gz", ".png"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(
                forbidden_pattern.search(text),
                f"found machine-local or internal manuscript token in {path.relative_to(REPO_ROOT)}",
            )

    def test_cavity_flow_solver_poisson_arakawa_and_simulate_cli(self):
        solver = CavityFlowSolver(reynolds=2000.0, grid_points=33)
        rng = np.random.default_rng(123)
        omega = np.zeros((33, 33))
        omega[1:-1, 1:-1] = rng.normal(size=(31, 31))
        psi = solver.solve_poisson(omega)
        lap = (
            psi[2:, 1:-1] + psi[:-2, 1:-1] + psi[1:-1, 2:] + psi[1:-1, :-2] - 4.0 * psi[1:-1, 1:-1]
        ) / (solver.h * solver.h)
        np.testing.assert_allclose(lap, -omega[1:-1, 1:-1], rtol=1e-11, atol=1e-11)

        # Arakawa Jacobian discrete kinetic energy conservation: sum(psi * J(psi, omega)) == 0
        j1 = (
            (psi[1:-1, 2:] - psi[1:-1, :-2]) * (omega[2:, 1:-1] - omega[:-2, 1:-1])
            - (psi[2:, 1:-1] - psi[:-2, 1:-1]) * (omega[1:-1, 2:] - omega[1:-1, :-2])
        ) / (4.0 * solver.h * solver.h)
        arak = (j1 + solver._j_plus_cross(psi, omega) - solver._j_plus_cross(omega, psi)) / 3.0
        self.assertAlmostEqual(float(np.sum(psi[1:-1, 1:-1] * arak)), 0.0, places=11)

        # Synthetic double-peaked bottom-right corner bubble -> c2 (BR) saddle b++ detection
        self.assertEqual(nearest_corner_index(0.15, 0.85), 0)  # c0 = TL
        self.assertEqual(nearest_corner_index(0.15, 0.15), 1)  # c1 = BL
        self.assertEqual(nearest_corner_index(0.85, 0.15), 2)  # c2 = BR

        yy, xx = np.meshgrid(solver.y, solver.x, indexing="ij")
        test_psi = -0.1 * np.sin(np.pi * xx) * np.sin(np.pi * yy)
        bump1 = 4e-3 * np.exp(-((xx - 0.80) ** 2 + (yy - 0.14) ** 2) / (2 * 0.04**2))
        bump2 = 4e-3 * np.exp(-((xx - 0.91) ** 2 + (yy - 0.24) ** 2) / (2 * 0.04**2))
        ridge = 1.5e-3 * np.exp(-((xx - 0.855) ** 2 + (yy - 0.19) ** 2) / (2 * 0.05**2))
        test_psi = np.where((xx > 0.68) & (yy < 0.34), bump1 + bump2 + ridge, test_psi)
        test_psi[0, :] = test_psi[-1, :] = test_psi[:, 0] = test_psi[:, -1] = 0.0
        topo = extract_flow_topology(test_psi)
        self.assertIn("b++", topo.cot)
        self.assertIn("c+2(b++,L-)", topo.annotated_cot)
        self.assertEqual(topo.corner_codes[2], 3)
        for sd in topo.saddle_points:
            self.assertGreaterEqual(float(sd["psi"]), 2e-5)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sim_out = root / "sim"
            args = [
                "simulate",
                "--re",
                "1500",
                "--grid",
                "33",
                "--duration",
                "0.6",
                "--sample-step",
                "0.05",
                "--no-spinup",
                "--out",
                str(sim_out),
            ]
            if importlib.util.find_spec("matplotlib"):
                args.insert(-2, "--plot")
            main(args)
            self.assertTrue((sim_out / "Re_1500_simulated.tsv").is_file())
            if importlib.util.find_spec("matplotlib"):
                self.assertTrue((sim_out / "cavity_integrated_tfda.svg").is_file())
                self.assertTrue((sim_out / "cavity_flow_snapshots.svg").is_file())

            g_out = root / "sim_graph"
            main(["graph", str(sim_out), "--sample-step", "0.05", "--out", str(g_out)])
            self.assertTrue((g_out / "1500_frames.csv").is_file())

            web_out = root / "web_export"
            main(["export-web", str(g_out), "--out", str(web_out)])
            self.assertTrue((web_out / "summary_web.json").is_file())
            self.assertTrue((web_out / "trajectories_web.json").is_file())

    def test_configs_resolve_inside_repo_and_statistical_edge_cases(self):
        # All non-null paths in configs/*.json must resolve inside REPO_ROOT/runs/core-graphs
        for cfg_path in sorted((REPO_ROOT / "configs").glob("*.json")):
            spec = read_spec(cfg_path)
            for item in [*spec.get("inputs", []), *spec.get("cases", [])]:
                resolved = case_path(cfg_path, item)
                if resolved is not None:
                    self.assertTrue(
                        resolved.is_relative_to(REPO_ROOT),
                        f"{cfg_path.name} path escapes repository: {resolved}",
                    )
                    self.assertEqual(resolved.parent.name, "core-graphs")

        # Codex F3 regression: identical permutation joint histograms must yield p == 1.0
        x = [1, 2, 1, 1, 2, 0, 0, 2, 2, 2, 2, 2, 2, 1, 0, 0, 1, 0, 0]
        y = np.resize([1, 2, 2], 19)
        df_te = pd.DataFrame({"time": np.arange(19, dtype=float), "x": x, "y": y})
        _, _, te_sum = te_sensitivity(
            df_te, "x", "y", histories=[1], horizons=[1], block_size=3, surrogates=199, seed=42
        )
        self.assertEqual(te_sum["p_block_exchangeability"], 1.0)

        # Codex F23 regression: dense_discrete_te sparse fallback preserves bijective relabeling
        n = 128
        xa = np.tile(np.arange(n), n)
        za = np.repeat(np.arange(n), n)[:, None]
        te_int, _, _, _ = dense_discrete_te(xa, za, xa)
        te_flt, _, _, _ = dense_discrete_te(xa / float(n), za, xa / float(n))
        self.assertAlmostEqual(te_int, 7.0, places=10)
        self.assertAlmostEqual(te_int, te_flt, places=10)

        # Unsigned anchor arrays in conditional_information must match signed anchors
        rng = np.random.default_rng(42)
        gx, gy, gz = rng.normal(size=120), rng.normal(size=120), rng.normal(size=120)
        c_signed = conditional_information(
            gx, gy, gz, neighbors=6, anchors=np.arange(120, dtype=np.int64), exclusion=8
        )
        c_unsigned = conditional_information(
            gx, gy, gz, neighbors=6, anchors=np.arange(120, dtype=np.uint32), exclusion=8
        )
        self.assertAlmostEqual(c_signed, c_unsigned, places=12)

        # Codex F22 & F24: categorical np.nan missingness in period_curve and graph node schema
        p_df = period_curve(
            ["A", "B", np.nan, "B"] * 4,
            np.arange(16, dtype=float),
            method="recurrence",
            min_period=2,
            max_period=4,
            categorical=True,
        )
        self.assertEqual(int(p_df.loc[p_df.lag_samples == 2, "valid_pairs"].iloc[0]), 7)

        g_df = pd.DataFrame(
            {
                "time": [0.0, 0.1, 0.2, 0.3],
                "state": ["A", "A", "B", "B"],
                "status": ["ok", "ok", "ok", "ok"],
                "energy": [np.nan, np.nan, 1.25, 1.75],
            }
        )
        g_res = build_graph(g_df, sample_step=0.1)
        self.assertIn("energy_mean", g_res.nodes.columns)
        self.assertAlmostEqual(
            float(g_res.nodes.loc[g_res.nodes.node_id == "B", "energy_mean"].iloc[0]), 1.5
        )
        self.assertEqual(len(dwell_time_summary(g_res.runs)), 2)

        # Order-2 Markov memory gain on deterministic figure-eight cycle A->X->B->X->A
        fig8 = ["A", "X", "B", "X"] * 30 + ["A", "X"]
        mem = jump_chain_memory(fig8)
        self.assertAlmostEqual(mem["h1_matched_bits"], 0.5, places=10)
        self.assertAlmostEqual(mem["h2_bits"], 0.0, places=10)
        self.assertAlmostEqual(mem["memory_gain_bits"], 0.5, places=10)
        self.assertEqual(transition_js_divergence(g_res.graph, g_res.graph), 0.0)

    def test_ghia_re1000_validation_and_low_re_exact_clock(self):
        # Low-Re IMEX step lands on exact physical clock without clamping drift (Codex F9)
        low_sol = CavityFlowSolver(reynolds=100.0, grid_points=33)
        low_sol.dt = 0.005
        low_sol.step(10)
        self.assertAlmostEqual(low_sol.time, 0.05, places=12)

        # Ghia-Ghia-Shin (1982) Re=1000 unregularized lid primary vortex validation (ref ~ -0.1189)
        ghia = CavityFlowSolver(reynolds=1000.0, grid_points=65, lid_exponent=0, wall_order=2)
        ghia.spinup(duration_per_stage=10.0)
        ghia.step(800)
        psi_min = float(np.min(ghia.psi))
        self.assertLess(psi_min, -0.112)
        self.assertGreater(psi_min, -0.124)


if __name__ == "__main__":
    unittest.main()
