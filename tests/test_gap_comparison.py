"""Regression checks for the matched interturn score and the paired tests."""

import unittest

import numpy as np
import pandas as pd

from experiments.gaussian_to_swiss_roll.swiss_gap_comparison import BAL, LIGHT, MATCHED, SU, event_masks, paired_tests
from experiments.gaussian_to_swiss_roll.swiss_region_mass import WIDTH, regions
from experiments.gaussian_to_swiss_roll.swiss_gap_formulations import reference


class ComparisonTest(unittest.TestCase):
    def test_separable_reference_against_dense_plan(self):
        from experiments.gaussian_to_swiss_roll.synthetic_reference import EXTENT, GridPlan, densities
        from experiments.gaussian_to_swiss_roll.synthetic_suite import NOISE, SWISS
        from experiments.gaussian_to_swiss_roll.transport_validation import grid

        n = 32
        rows = {r["method"]: r for r in reference(n, EXTENT)}
        dense = GridPlan(SWISS, 1, 4, NOISE, n)
        nodes = grid(n, EXTENT)
        a, _ = densities(SWISS, nodes, NOISE)
        prob = (
            (a / a.sum())
            @ dense.probabilities(nodes)
            @ regions(dense.support)["between_turns"]
        )
        self.assertAlmostEqual(rows[SU]["common"], prob, places=10)
        self.assertAlmostEqual(rows[SU]["native"], prob, places=10)
        self.assertEqual(rows[BAL]["common"], rows[BAL]["target"])

    def test_primary_region_matches_archived_ablation(self):
        points = np.random.default_rng(99).normal(size=(2000, 2))
        masks = event_masks(points)
        np.testing.assert_array_equal(masks[WIDTH], regions(points)["between_turns"])
        self.assertTrue(np.all(~masks[0.24] | masks[WIDTH]))
        self.assertTrue(np.all(~masks[WIDTH] | masks[0.10]))

    def test_wins_direction_ties_and_two_primary_comparisons(self):
        errors = pd.DataFrame(
            {
                SU: [1.0] * 8,
                BAL: [2.0] * 8,
                LIGHT: [2.0] * 5 + [1.0] * 3,
                MATCHED: [0.0] * 8,
            }
        )
        result = paired_tests(errors).set_index("baseline")
        self.assertEqual(result.loc[BAL, "wins"], 8)
        self.assertEqual(result.loc[BAL, "mean_difference_pp"], -1)
        self.assertEqual(result.loc[BAL, "holm_p"], 2 / 256)
        self.assertEqual(result.loc[LIGHT, "ties"], 3)
        self.assertEqual(result.loc[LIGHT, "holm_p"], 1 / 32)
        self.assertTrue(np.isnan(result.loc[MATCHED, "holm_p"]))
