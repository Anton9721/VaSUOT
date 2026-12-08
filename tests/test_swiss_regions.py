from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from swiss_region_mass import centerline, marginal, regions


class SwissRegionsTest(unittest.TestCase):
    def test_interturn_mask_and_strict_corner(self):
        # The positive horizontal ray crosses at 2π and 4π, the negative ray only at 3π.
        points = np.array(
            [
                [3 * np.pi / 7.5, 0],
                [-1.3, 0],
                [0.1, 0],
                [2.0, 1.1],
                [2.1, 1.0],
                [2.1, 1.1],
            ]
        )
        masks = regions(points)
        self.assertEqual(
            masks["between_turns"].tolist(), [True, False, False, False, False, False]
        )
        self.assertEqual(
            masks["upper_right"].tolist(), [False, False, False, False, False, True]
        )
        self.assertFalse(
            regions(centerline(np.linspace(1.5 * np.pi, 4.5 * np.pi, 60)))[
                "off_band"
            ].any()
        )

    def test_flat_potential_gives_gaussian_convolution(self):
        # X ~ N(0,I), Y|X ~ N(X,I), hence Y ~ N(0,2I).
        n = 400
        axis = -10 + (np.arange(n) + 0.5) * 20 / n
        mass = marginal(np.ones((n, n)), axis, 48)
        probability = mass[np.ix_(axis > 2, axis > 1)].sum()
        self.assertAlmostEqual(
            probability, ndtr(-2 / np.sqrt(2)) * ndtr(-1 / np.sqrt(2)), delta=7e-6
        )
