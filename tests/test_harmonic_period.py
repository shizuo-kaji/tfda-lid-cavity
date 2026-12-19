import unittest

import numpy as np

from lid_cavity.harmonic_period import harmonic_candidates, indicator_spectrum, phase_template_check


class HarmonicPeriodTests(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(0, 160, 0.04)
        self.period = 5.137
        phase = (self.time / self.period) % 1
        self.values = ((phase % 0.5) > 0.25).astype(float)
        self.values[phase > 0.88] = 2
        self.values[113::197] = np.nan

    def test_harmonic_dominance_retains_true_base(self):
        candidates = harmonic_candidates(self.values, self.time, train_samples=2000)
        near_base = candidates.iloc[(candidates.period - self.period).abs().argmin()]
        near_half = candidates.iloc[(candidates.period - self.period / 2).abs().argmin()]
        self.assertLess(abs(near_base.period - self.period), 0.02)
        self.assertGreater(near_base.test_skill, 0.85)
        self.assertGreater(near_base.test_skill - near_half.test_skill, 0.1)

    def test_label_permutation_and_clock_origin_invariance(self):
        renamed = self.values.copy()
        for old, new in [(0, 70), (1, -20), (2, 800)]:
            renamed[self.values == old] = new
        a = indicator_spectrum(self.values, self.time)
        b = indicator_spectrum(renamed, self.time + 5000)
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8)
        a = phase_template_check(
            self.values, self.time, train_samples=2000, frequency=1 / self.period
        )
        b = phase_template_check(
            renamed, self.time + 5000, train_samples=2000, frequency=1 / self.period
        )
        for key in ["train_loss", "test_brier", "test_skill"]:
            self.assertAlmostEqual(a[key], b[key], places=8)

    def test_heldout_changes_cannot_change_fitted_frequency(self):
        changed = self.values.copy()
        changed[2000:] = np.random.default_rng(43).integers(0, 3, 2000)
        a = harmonic_candidates(self.values, self.time, train_samples=2000, max_peaks=2)
        b = harmonic_candidates(changed, self.time, train_samples=2000, max_peaks=2)
        np.testing.assert_array_equal(a.frequency, b.frequency)
        np.testing.assert_allclose(a.train_loss, b.train_loss, atol=1e-13)
        self.assertLess(b.test_skill.max(), 0.05)


if __name__ == "__main__":
    unittest.main()
