import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from lid_cavity.cot import annotate, corner_code, reduced_label
from lid_cavity.embedding import delay_embed
from lid_cavity.graph import build_graph, graph_metrics, transition_spectrum
from lid_cavity.information import transfer_entropy
from lid_cavity.io import merge_energy, read_cots, select_window
from lid_cavity.markov import empirical_transition, fit_generator, small_step_generator
from lid_cavity.period import period_candidates


class AnalysisTests(unittest.TestCase):
    def frame(self, states, times=None):
        return pd.DataFrame(
            {
                "time": np.arange(len(states), dtype=float) if times is None else times,
                "state": states,
                "energy": np.arange(len(states), dtype=float),
            }
        )

    def test_errors_gaps_and_short_runs_do_not_invent_edges(self):
        for states, times, minimum in [
            (["A", None, "B"], None, 1),
            (["A", "B"], [0.0, 2.0], 1),
            (["A", "A", "X", "B", "B"], None, 2),
        ]:
            result = build_graph(
                self.frame(states, times),
                sample_step=1,
                min_run_samples=minimum,
                error_policy="break",
            )
            self.assertEqual(result.graph.number_of_edges(), 0)
        result = build_graph(self.frame(["A", "A", "B", "B", "A"]), sample_step=1)
        self.assertEqual(
            {edge: {"weight": attrs["weight"]} for edge, attrs in dict(result.graph.edges).items()},
            {("A", "B"): {"weight": 1}, ("B", "A"): {"weight": 1}},
        )
        self.assertEqual(result.graph.nodes["A"]["sample_count"], 3)
        self.assertEqual(result.graph.nodes["A"]["exposure_time"], 2)
        self.assertAlmostEqual(result.graph.nodes["A"]["energy_mean"], 5 / 3)

    def test_jump_and_sample_chains_are_distinct(self):
        frame = self.frame(["A", "A", "B", "B", "A"])
        jump = build_graph(frame, sample_step=1).graph
        sampled = build_graph(frame, sample_step=1, mode="sample").graph
        self.assertFalse(jump.has_edge("A", "A"))
        self.assertEqual(sampled["A"]["A"]["weight"], 1)
        self.assertEqual(graph_metrics(jump)["conditional_entropy_bits"], 0)
        self.assertAlmostEqual(graph_metrics(sampled)["conditional_entropy_bits"], 1)
        self.assertTrue(np.allclose(transition_spectrum(jump)["modulus"], 1))

    def test_terminal_rows_are_unidentified(self):
        graph = build_graph(self.frame(["A", "B"]), sample_step=1).graph
        with self.assertRaisesRegex(ValueError, "no observed departure"):
            transition_spectrum(graph)
        p, _ = empirical_transition([0, 1], 2)
        self.assertTrue(np.isnan(p[1]).all())
        with self.assertRaises(ValueError):
            small_step_generator([0, 1], 2, sample_step=1)

    def test_markov_generator_and_fit(self):
        q, counts, exposure = small_step_generator([0, 0, 1, 1, 0], 2, sample_step=0.5)
        np.testing.assert_array_equal(counts, [[0, 1], [1, 0]])
        np.testing.assert_allclose(exposure, [1, 1])
        np.testing.assert_allclose(q, [[-1, 1], [1, -1]])
        from scipy.linalg import expm

        fitted = fit_generator(expm(q * 0.1), q * 0.8, sample_step=0.1)
        np.testing.assert_allclose(fitted, q, atol=0.002)
        for states in [[-1, 0], [0, 2], [0.2, 0.8]]:
            with self.assertRaises(ValueError):
                empirical_transition(states, 2)

    def test_annotation_is_fixed_nearest_center_and_retains_failures(self):
        frame = pd.DataFrame(
            {
                "cot": ["B+{c+.c+(b++)}", "error", "B+{c+}", "B+{c+}"],
                "info": ["[(5e1,0),(50,50)]", "[]", "[]", "[(25,25)]"],
            }
        )
        out = annotate(frame)
        self.assertEqual(out.state.iloc[0], "B+{c+0.c+1(b++)}")
        self.assertEqual(out.c0.iloc[0], 1)
        self.assertEqual(out.c1.iloc[0], 3)
        self.assertEqual(out.state.isna().sum(), 3)
        self.assertIn("ambiguous", out.status.iloc[3])
        self.assertEqual(corner_code("B+{c+0(a(b++)).c+10}", 11)[0], 3)
        self.assertEqual(corner_code("B+{c+10}", 11)[1], 0)
        self.assertEqual(reduced_label("B+{c+0(foo{bar}).L-}"), "c+0(foo{bar}).c-")

    def test_energy_missing_values_and_cardinality(self):
        frame = pd.DataFrame({"time": [0.01, 0.02, 0.03]})
        self.assertTrue(merge_energy(frame, None).energy.isna().all())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "energy.tsv"
            path.write_text("0 0 1 2 3 4 0.01\n0 0 5 6 7 8 0.03\n")
            merged = merge_energy(frame, path)
            self.assertEqual(len(merged), 3)
            self.assertEqual(merged.energy.iloc[0], 1)
            self.assertTrue(np.isnan(merged.energy.iloc[1]))
            path.write_text("0 0 1 2 3 4 0.01\n0 0 5 6 7 8 0.01\n")
            with self.assertRaises(ValueError):
                merge_energy(frame, path)

    def test_input_sorting_duplicates_and_half_open_window(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.tsv"
            path.write_text("time\tcot\tinfo\n2\tB+{}\t[]\n1\tB+{}\t[]\n3\tB+{}\t[]\n")
            frame = read_cots([path])
            self.assertEqual(frame.time.tolist(), [1, 2, 3])
            self.assertEqual(select_window(frame, start=1, end=3).time.tolist(), [1, 2])
            with self.assertRaises(ValueError):
                read_cots([path, path])

    def test_embedding_anchors_and_multichannel_shape(self):
        x = np.arange(10)
        vectors, anchors = delay_embed(x, dimension=3, delay=2, stride=2)
        np.testing.assert_array_equal(anchors, [4, 6, 8])
        np.testing.assert_array_equal(vectors[0], [4, 2, 0])
        vectors, _ = delay_embed(np.column_stack([x, x + 10]), dimension=3)
        np.testing.assert_array_equal(vectors[0], [2, 12, 1, 11, 0, 10])

    def test_numeric_period_and_vector_time_axis(self):
        t = np.arange(1000) * 0.01
        x = np.sin(2 * np.pi * t)
        for method in ["acf", "fft"]:
            single = period_candidates(x, t, method=method, min_period=0.5, max_period=2)
            multi = period_candidates(
                np.column_stack([x, 10 * x]), t, method=method, min_period=0.5, max_period=2
            )
            self.assertAlmostEqual(single.period.iloc[0], 1, delta=0.02)
            pd.testing.assert_frame_equal(single, multi)
        with self.assertRaises(ValueError):
            period_candidates(x, t**2, method="acf")
        self.assertTrue(period_candidates(np.ones(len(t)), t, method="acf").empty)

    def test_categorical_period_is_relabel_invariant_and_missing_aware(self):
        x = np.tile(["A", "B", "C"], 50).astype(object)
        t = np.arange(len(x)) * 0.1
        x[8] = None
        recoded = [{"A": "zzz", "B": "a", "C": "b", None: None}[v] for v in x]
        a = period_candidates(x, t, min_period=0.2, max_period=2)
        b = period_candidates(recoded, t, min_period=0.2, max_period=2)
        pd.testing.assert_frame_equal(a, b)
        self.assertAlmostEqual(a.period.iloc[0], 0.3)
        self.assertLess(a.pair_coverage.iloc[0], 1)
        with self.assertRaises(ValueError):
            period_candidates(np.arange(len(x)) % 3, t, method="fft", categorical=True)

    def test_transfer_entropy_direction_and_label_invariance(self):
        rng = np.random.default_rng(7)
        source = rng.integers(0, 2, 50000)
        target = np.r_[0, source[:-1]]
        self.assertGreater(transfer_entropy(source, target), 0.99)
        self.assertLess(transfer_entropy(target, source), 0.002)
        self.assertAlmostEqual(
            transfer_entropy(source, target), transfer_entropy(source * 100 + 7, target * 5 + 1)
        )
        self.assertEqual(transfer_entropy(source, np.ones(len(source), dtype=int)), 0)
        labels = np.where(source == 0, "a", "b").astype(object)
        targets = np.where(target == 0, "x", "y").astype(object)
        self.assertAlmostEqual(transfer_entropy(labels, targets), transfer_entropy(source, target))


if __name__ == "__main__":
    unittest.main()
