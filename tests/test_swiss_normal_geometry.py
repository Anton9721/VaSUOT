"""Normal displacement, local variance and coverage of the known spiral."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from swiss_normal_geometry import (
    BINS,
    FIRST,
    LAST,
    NormalSpiralSampler,
    frame,
    profile,
    project,
)


class NormalGeometryTest(unittest.TestCase):
    def test_signed_offsets_and_clean_control(self):
        t = np.linspace(FIRST + 0.015, LAST - 0.015, 301)
        position, v, _ = frame(t)
        n = np.column_stack((v[:, 1], -v[:, 0])) / np.linalg.norm(v, axis=1)[:, None]
        offsets = 0.21 * np.sin(1.7 * t)
        actual_t, r, dist = project(position + n * offsets[:, None])
        np.testing.assert_allclose(actual_t, t, atol=2e-10)
        np.testing.assert_allclose(r, offsets, atol=2e-10)
        np.testing.assert_allclose(dist, np.abs(offsets), atol=2e-10)
        for sigma in (0.0, 0.14):
            y = NormalSpiralSampler(sigma, device="cpu", seed=517).sample(20000)
            measured, _ = profile(project(y))
            self.assertAlmostEqual(measured["variance"], sigma**2, delta=0.0007)

    def test_equal_angle_weight_and_missing_bins(self):
        t = FIRST + (np.arange(BINS) + 0.5) * (LAST - FIRST) / BINS
        weights = np.repeat(np.arange(1, BINS + 1), 2)
        r = np.tile([-1.0, 1.0], BINS)
        coords = (np.repeat(t, 2), r, np.abs(r))
        measured, _ = profile(coords, weights)
        self.assertAlmostEqual(measured["variance"], 1)
        self.assertGreater(measured["coverage_tv"], 0)
        missing, _ = profile(tuple(x[2:] for x in coords), weights[2:])
        self.assertTrue(np.isnan(missing["variance"]))
        self.assertEqual(missing["bins_evaluable"], BINS - 1)
