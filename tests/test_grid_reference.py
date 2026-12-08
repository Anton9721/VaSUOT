"""Check the separable Sinkhorn reference against a direct 2D POT solve."""
from pathlib import Path
import sys
import unittest

import numpy as np
import ot
from scipy.stats import multivariate_normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "common"))
from reference import Reference, SIGMA, SOURCE, TARGET


class GridReferenceTest(unittest.TestCase):
    def test_full_plan_and_conditional_extension(self):
        ref = Reference(eps=1.0, tau=1.0, cells=16)
        grid = ref.axes[0].grid
        xy = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)

        def weights(means, masses):
            density = sum(w * multivariate_normal.pdf(xy, m, SIGMA**2 * np.eye(2))
                          for m, w in zip(means, masses))
            return density / density.sum()

        cost = 0.5 * ot.dist(xy, xy)
        plan = ot.unbalanced.sinkhorn_unbalanced(
            weights(SOURCE, [.5, .5]), weights(TARGET, [.9, .1]), cost,
            1.0, (np.inf, 1.0), c=np.ones_like(cost), stopThr=1e-13)
        product = np.kron(ref.axes[0].plan, ref.axes[1].plan)
        self.assertLess(np.abs(plan - product).sum(), 1e-9)
        expected = (plan @ xy) / plan.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(ref.barycenter(xy), expected, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
