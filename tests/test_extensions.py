import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import digamma

from lid_cavity.continuous_information import (
    conditional_information,
    shuffle_continuous_blocks,
    te_tuples,
)
from lid_cavity.information import _triples_te, dense_discrete_te
from lid_cavity.io import merge_energy


class ExtensionTests(unittest.TestCase):
    def test_dense_te_equals_counted_joint(self):
        rng = np.random.default_rng(71)
        for bins in [2, 3, 4, 6]:
            source = rng.integers(0, bins, 500)
            past = rng.integers(0, bins, (500, 3))
            future = (source + past[:, 0]) % bins
            slow = _triples_te(source, past, future)
            fast = dense_discrete_te(source, past, future)
            np.testing.assert_allclose(slow, fast, rtol=1e-13, atol=1e-13)

    @unittest.skipUnless(importlib.util.find_spec("pyEDM"), "optional pyEDM unavailable")
    def test_ccm_strict_exclusion_for_unordered_library(self):
        from pyEDM.CCM import CCM

        from lid_cavity.ccm_neighbors import install_strict_neighbors

        rng = np.random.default_rng(9)
        frame = pd.DataFrame(
            {"time": np.arange(90), "x": rng.normal(size=90), "y": rng.normal(size=90)}
        )
        c = CCM(
            dataFrame=frame,
            columns="x",
            target="y",
            E=2,
            tau=-1,
            Tp=0,
            libSizes=[20],
            sample=1,
            exclusionRadius=7,
            sequential=True,
        )
        s = c.FwdMap
        s.EmbedData()
        s.RemoveNan()
        install_strict_neighbors(s)
        s.lib_i = np.array(
            [80, 10, 30, 50, 70, 20, 40, 60, 5, 85, 15, 25, 35, 45, 55, 65, 75, 82, 8, 3]
        )
        s.FindNeighbors()
        neighbors = s.knn_neighbors.copy()
        self.assertTrue((np.abs(s.pred_i[:, None] - neighbors) > 7).all())
        d = cdist(s.Embedding.iloc[s.pred_i], s.Embedding.iloc[s.lib_i])
        d[np.abs(s.pred_i[:, None] - s.lib_i) <= 7] = np.inf
        expected = np.sort(d, axis=1)[:, :3]
        np.testing.assert_allclose(s.knn_distances, expected)
        s.lib_i = s.lib_i[::-1]
        s.FindNeighbors()
        np.testing.assert_array_equal(neighbors, s.knn_neighbors)
        # The bounded-memory path must produce exactly the same neighbours.
        del s.FindNeighbors
        install_strict_neighbors(s, max_cache_entries=0)
        s.FindNeighbors()
        np.testing.assert_array_equal(neighbors, s.knn_neighbors)

    @unittest.skipUnless(importlib.util.find_spec("pyEDM"), "optional pyEDM unavailable")
    def test_strict_ccm_matches_pyedm_when_no_exclusion_bug_applies(self):
        import pyEDM

        from lid_cavity.ccm_neighbors import strict_ccm

        rng = np.random.default_rng(11)
        frame = pd.DataFrame(
            {"time": np.arange(110), "x": rng.normal(size=110), "y": rng.normal(size=110)}
        )
        for h in [-2, 0, 2]:
            args = dict(
                dataFrame=frame,
                columns="x",
                target="y",
                E=3,
                tau=-2,
                Tp=h,
                libSizes=[30],
                sample=3,
                seed=10,
                exclusionRadius=0,
                sequential=True,
            )
            pd.testing.assert_frame_equal(strict_ccm(**args), pyEDM.CCM(**args))

    def test_fortran_exponents(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "energy.tsv"
            p.write_text(
                "0 0 1.0D-1 2.0E+1 5.315751096735140-319 1.4E+5 5000.01\n1 0 1.1D-1 2.1E+1 .2E-1 1.5E+5 5000.02\n"
            )
            result = merge_energy(pd.DataFrame({"time": [5000.01, 5000.02]}), p)
            np.testing.assert_allclose(result.energy, [0.1, 0.11])
            self.assertGreater(result.angular_momentum.iloc[0], 0)
            self.assertLess(result.angular_momentum.iloc[0], 1e-300)

    def test_knn_matches_brute_force_with_gapped_time(self):
        rng = np.random.default_rng(93)
        x, y, z = rng.normal(size=(3, 140))
        t = np.cumsum(rng.integers(1, 4, 140))
        eligible = np.abs(t[:, None] - t) > 5
        joint = cdist(np.column_stack([x, y, z]), np.column_stack([x, y, z]), metric="chebyshev")
        joint[~eligible] = np.inf
        radius = np.sort(joint, axis=1)[:, 3]

        def counts(a):
            return ((cdist(a, a, metric="chebyshev") < radius[:, None]) & eligible).sum(axis=1)

        expected = (
            digamma(4)
            + np.mean(
                digamma(counts(z[:, None]) + 1)
                - digamma(counts(np.column_stack([x, z])) + 1)
                - digamma(counts(np.column_stack([y, z])) + 1)
            )
        ) / np.log(2)
        self.assertAlmostEqual(
            conditional_information(x, y, z, neighbors=4, anchors=t, exclusion=5),
            expected,
            places=12,
        )

    def test_gaussian_cmi_and_known_te_direction(self):
        rng = np.random.default_rng(110)
        x, z, noise = rng.normal(size=(3, 5000))
        y = x + noise
        self.assertAlmostEqual(conditional_information(x, y, z), 0.5, delta=0.06)
        self.assertLess(abs(conditional_information(x, noise, z)), 0.06)
        y = np.roll(x, 1) + 0.5 * noise
        a, b, c, t = te_tuples(x, y, history=1, delay=1, horizon=1)
        forward = conditional_information(a, b, c, anchors=t, exclusion=3)
        a, b, c, t = te_tuples(y, x, history=1, delay=1, horizon=1)
        reverse = conditional_information(a, b, c, anchors=t, exclusion=3)
        self.assertGreater(forward, 0.8)
        self.assertLess(abs(reverse), 0.06)

    def test_signed_block_shuffle_and_missing_clock(self):
        x = np.arange(-30.0, 30.0)
        x[7] = np.nan
        y, _ = shuffle_continuous_blocks(x, 10, np.random.default_rng(2))
        np.testing.assert_array_equal(np.isnan(x), np.isnan(y))
        np.testing.assert_allclose(np.sort(x[np.isfinite(x)]), np.sort(y[np.isfinite(y)]))
        _, _, _, t = te_tuples(x, x, history=2, delay=3, horizon=2)
        self.assertFalse(np.isin([5, 7, 10], t).any())


if __name__ == "__main__":
    unittest.main()
