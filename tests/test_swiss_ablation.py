"""Check the direct conditional sampler used to isolate training ablations."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from synthetic_suite import BAL, SU, Run
from swiss_study import quadrature_draws
from metrics import conditional_variance


class SwissAblationTest(unittest.TestCase):
    def test_quadratic_conditionals_match_with_opposite_potential_conventions(self):
        x = torch.linspace(-1, 1, 256).reshape(128, 2)

        def potential(y):
            return 0.5 * y.square().sum(-1, keepdim=True)

        su = quadrature_draws(potential, Run(method=SU), x)
        balanced = quadrature_draws(lambda y: -potential(y), Run(method=BAL), x)
        for actual, expected in zip(su, balanced):
            np.testing.assert_array_equal(actual, expected)
        # Each coordinate has variance 1/2 for this quadratic at unit entropy.
        self.assertAlmostEqual(conditional_variance(su[1]), 1.0, delta=0.05)
        np.testing.assert_allclose(su[1].mean(axis=(0, 1)), x.mean(0).numpy() / 2, atol=0.04)
