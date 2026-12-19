import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from lid_cavity.benchmarks import benchmark_series
from lid_cavity.categorical import (
    PredictionConfig,
    categorical_analysis,
    encode_labels,
    examples,
    probabilities,
    split_intervals,
    tune,
)
from lid_cavity.ccm import tuned_convergence
from lid_cavity.graph import build_graph
from lid_cavity.information import te_sensitivity
from lid_cavity.period import compare_period_windows
from lid_cavity.resampling import holm, shuffle_blocks
from lid_cavity.sensitivity import growth_models, window_diagnostics
from lid_cavity.study import run_study


class ProtocolTests(unittest.TestCase):
    def config(self):
        return PredictionConfig(
            dimensions=(1, 2),
            delays=(1,),
            horizons=(-1, 0, 1),
            library_sizes=(60, 120),
            neighbors=8,
            prediction_stride=3,
            tuning_horizon=1,
            seeds=(12,),
            surrogates=3,
            block_size=20,
        )

    def test_skip_joins_errors_but_keeps_time_and_barriers(self):
        frame = pd.DataFrame({"time": [0.0, 1.0, 2.0, 3.0], "state": ["A", None, "A", "B"]})
        result = build_graph(frame, sample_step=1)
        self.assertEqual(len(result.runs), 2)
        self.assertEqual(result.graph["A"]["B"]["weight"], 1)
        frame.state = ["A", None, "B", "A"]
        result = build_graph(frame, sample_step=1)
        self.assertEqual(result.graph["A"]["B"]["skipped_error_frames"], 1)
        pd.testing.assert_series_equal(result.frames.time, frame.time)
        self.assertFalse(build_graph(frame, sample_step=1, mode="sample").graph.has_edge("A", "B"))
        frame.time = [0.0, 1.0, 3.0, 4.0]
        self.assertFalse(build_graph(frame, sample_step=1).graph.has_edge("A", "B"))

    def test_hamming_ties_and_relabeling(self):
        library = np.array([[0], [0], [0], [0]])
        predicted = probabilities(library, np.array([0, 0, 1, 1]), np.array([[0]]), 2, 1)
        np.testing.assert_allclose(predicted, [[0.5, 0.5]])
        frame = benchmark_series("one_way", samples=600, seed=10)
        config = self.config()
        curve, tuning, null, summary = categorical_analysis(frame, "x", "y", config)
        changed = frame.copy()
        changed.x = changed.x.map({0: "z", 1: "a"})
        changed.y = changed.y.map({0: "red", 1: "blue"})
        other, _, other_null, other_summary = categorical_analysis(changed, "x", "y", config)
        pd.testing.assert_frame_equal(curve, other)
        pd.testing.assert_frame_equal(null, other_null)
        self.assertEqual(
            summary["p_block_exchangeability"], other_summary["p_block_exchangeability"]
        )
        self.assertGreater(curve[curve.horizon == 1].incremental_gain.mean(), 0.25)
        self.assertTrue((curve[curve.horizon == 0].own_history_brier < 0.001).all())

    def test_tuning_does_not_use_test_and_no_cross_boundary_embeddings(self):
        frame = benchmark_series("one_way", samples=600, seed=10)
        config = self.config()
        parts = split_intervals(len(frame), config.validate())
        x = encode_labels(frame.x)
        setting, table = tune(x, parts, config)
        changed = x.copy()
        changed[parts[2][0] :] = 1 - changed[parts[2][0] :]
        other, other_table = tune(changed, parts, config)
        self.assertEqual(setting, other)
        pd.testing.assert_frame_equal(table, other_table)
        _, _, _, anchors = examples(x, x, parts[2], (2, 1), (2, 1), -2)
        self.assertGreaterEqual(anchors.min() - 2, parts[2][0])
        with self.assertRaises(ValueError):
            replace(config, gap=0).validate()

    def test_block_permutation_mask_and_holm(self):
        x = np.arange(101)
        x[[5, 23, 70]] = -1
        shuffled, count = shuffle_blocks(x, 10, np.random.default_rng(4))
        self.assertEqual(count, 9)
        np.testing.assert_array_equal(x < 0, shuffled < 0)
        np.testing.assert_array_equal(np.sort(x), np.sort(shuffled))
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_te_known_direction_missing_and_grid_null(self):
        frame = benchmark_series("one_way", samples=1200, seed=5)
        frame.loc[10, "x"] = np.nan
        table, null, summary = te_sensitivity(
            frame, "x", "y", histories=[1, 2], horizons=[1, 2], block_size=20, surrogates=9, seed=11
        )
        self.assertGreater(table.query("history == 1 and horizon == 1").te_bits.iloc[0], 0.5)
        self.assertEqual(len(null), 9)
        self.assertGreaterEqual(summary["p_block_exchangeability"], 0.1)
        self.assertTrue((table.valid_tuples < 1200).all())

    def test_period_windows_preserve_physical_clock(self):
        t = np.arange(4000) * 0.01
        state = np.where(np.sin(2 * np.pi * t) > 0, "A", "B").astype(object)
        state[200] = None
        frame = pd.DataFrame({"time": t, "state": state, "energy": np.sin(2 * np.pi * t)})
        candidates, summary = compare_period_windows(
            frame, window_samples=1000, min_period=0.5, max_period=2
        )
        self.assertEqual(len(summary), 3)
        self.assertTrue((summary.windows_with_candidate == 4).all())
        np.testing.assert_allclose(summary["mean"], 1, atol=0.02)
        np.testing.assert_allclose(candidates.frequency_resolution, 0.1)

    def test_no_period_is_reported_for_every_method(self):
        frame = pd.DataFrame({"time": np.arange(2000) * 0.01, "state": "A", "energy": 1.0})
        candidates, summary = compare_period_windows(
            frame, window_samples=1000, min_period=0.5, max_period=2
        )
        self.assertEqual(len(summary), 3)
        self.assertTrue((summary.windows_with_candidate == 0).all())
        self.assertTrue(summary["mean"].isna().all())
        self.assertTrue((candidates.status == "no_candidate").all())

    def test_sensitivity_discovery_and_pending_external_data(self):
        t = np.arange(1000) * 0.01
        frame = pd.DataFrame(
            {"time": t, "state": np.where(np.arange(1000) % 2, "A", "B"), "energy": 1 + np.sin(t)}
        )
        diagnostics = window_diagnostics(frame, window_samples=250, sample_step=0.01)
        self.assertTrue((diagnostics["windows"].nodes == 2).all())
        self.assertTrue((diagnostics["discovery"].states_discovered == 2).all())
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frame.to_csv(root / "data.csv", index=False)
            base = {
                "reynolds": 14000,
                "grid_points": 65,
                "solver_dt": 0.001,
                "threshold": 0.0005,
                "sample_step": 0.01,
                "initial_condition": "unverified",
            }
            spec = {
                "kind": "sensitivity",
                "window_time": 2.5,
                "cases": [
                    {**base, "id": "baseline", "path": "data.csv"},
                    {**base, "id": "fine", "grid_points": 129, "path": None},
                    {
                        **base,
                        "id": "downsample",
                        "sample_step": 0.02,
                        "stride": 2,
                        "path": "data.csv",
                    },
                ],
            }
            (root / "study.json").write_text(json.dumps(spec))
            status = run_study(root / "study.json", root / "out")
            self.assertEqual(
                status.status.tolist(), ["evaluated", "requires_external_data", "evaluated"]
            )
            self.assertTrue((root / "out/manifest.json").exists())

    def test_growth_comparison_uses_late_windows_as_test(self):
        table = pd.DataFrame(
            [
                {
                    "reynolds": re,
                    "window": w,
                    "window_time": 50,
                    "nodes": 6 + ((re - 14000) / 1000) ** 2 + w * 0.1,
                }
                for re in [14000, 14400, 14800, 15200, 15600, 16000]
                for w in range(4)
            ]
        )
        models, predictions = growth_models(table)
        self.assertEqual(set(models.model), {"smooth_quadratic", "hinge", "power_onset"})
        self.assertTrue(np.isfinite(models.test_rmse).all())
        self.assertTrue((predictions[predictions.test].window >= 2).all())

    @unittest.skipUnless(importlib.util.find_spec("pyEDM"), "optional CCM dependency not installed")
    def test_numeric_ccm_tuning_then_heldout_curve(self):
        t = np.arange(200, dtype=float)
        frame = pd.DataFrame({"time": t, "x": np.sin(t / 6), "y": np.cos(t / 6)})
        curve, tuning, summary = tuned_convergence(
            frame,
            columns="x",
            target="y",
            dimensions=[2, 3],
            delays=[1],
            tuning_horizon=1,
            library_sizes=[12, 20],
            samples=2,
            seeds=[3],
            horizons=[-1, 0, 1],
        )
        self.assertEqual(len(curve), 12)
        self.assertEqual(len(tuning), 4)
        self.assertGreater(summary["intervals"][2][0], summary["intervals"][1][1])


if __name__ == "__main__":
    unittest.main()
