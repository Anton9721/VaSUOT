"""Cross-check the continuous-entropy cell volumes of the two-marginal benchmark."""

from pathlib import Path
import sys
import unittest

import numpy as np
import ot
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from light_benchmark import native_reference
from synthetic_suite import SWISS
from transport_validation import task_event


class LightReferenceTest(unittest.TestCase):
    def test_separable_scaling_matches_dense_two_sided_pot(self):
        n = 16
        for eps, tau in ((1.0, 1.0), (0.5, 1.0), (1.0, 0.25), (1.5, 4.0)):
            with self.subTest(eps=eps, tau=tau):
                nodes, a, b, mass, event = native_reference(
                    SWISS, n, eps=eps, target_tau=tau
                )
                x, y = a > 1e-70, b > 1e-70
                cost = cdist(nodes[x], nodes[y], "sqeuclidean") / 2
                plan = ot.unbalanced.sinkhorn_unbalanced(
                    a[x],
                    b[y],
                    cost,
                    eps,
                    (1, tau),
                    reg_type="kl",
                    c=np.full_like(cost, (12 / n) ** 4),
                    stopThr=1e-13,
                    numItermax=2000,
                )
                self.assertAlmostEqual(plan.sum(), mass, places=9)
                self.assertAlmostEqual(
                    plan[:, task_event(SWISS, nodes[y])].sum() / mass, event, places=9
                )
