"""POT reference on a uniform two-dimensional Cartesian quadrature grid."""

import numpy as np
import ot
from scipy.special import softmax
from scipy.spatial.distance import cdist

from experiments.gaussian_to_swiss_roll.synthetic_suite import IMB, OUT, OUTLIER_X, BOUNDARY, SIGMA

GRIDS = (36, 48, 72)
EXTENT = 4.5


def densities(task, xy, noise):
    def normal(center, sigma):
        return np.exp(-np.square(xy - center).sum(axis=1) / (2 * sigma**2))

    if task == IMB:
        return (
            0.5 * normal([-1, -0.35], SIGMA) + 0.5 * normal([1, -0.35], SIGMA),
            0.9 * normal([-1, 0.35], SIGMA) + 0.1 * normal([1, 0.35], SIGMA),
        )
    if task == OUT:
        return normal([0, -0.35], SIGMA), (
            0.95 * normal([0, 0.35], SIGMA) + 0.05 * normal([OUTLIER_X, 0.35], SIGMA)
        )
    t = 1.5 * np.pi + (np.arange(2048) + 0.5) * (3 * np.pi / 2048)
    curve = np.column_stack((t * np.cos(t), t * np.sin(t))) / 7.5
    sigma = noise / 7.5
    target = np.concatenate(
        [
            np.exp(-cdist(block, curve, "sqeuclidean") / (2 * sigma**2)).mean(axis=1)
            for block in np.array_split(xy, 32)
        ]
    )
    return normal([0, 0], 1), target


class GridPlan:
    def __init__(self, task, eps, tau, noise, n, balanced=False):
        self.eps = eps
        axis = -EXTENT + (np.arange(n) + 0.5) * 2 * EXTENT / n
        xy = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
        a, b = densities(task, xy, noise)
        keep_x, keep_y = a > a.max() * 1e-35, b > b.max() * 1e-100
        a, b = a[keep_x], b[keep_y]
        a, b = a / a.sum(), b / b.sum()
        self.support = xy[keep_y]
        cost = 0.5 * cdist(xy[keep_x], self.support, "sqeuclidean")
        if balanced:
            plan, info = ot.sinkhorn(a, b, cost, eps, numItermax=5000, stopThr=1e-12, log=True)
            self.log_v = np.log(info["v"])
        else:
            plan, info = ot.unbalanced.sinkhorn_unbalanced(
                a,
                b,
                cost,
                eps,
                (np.inf, tau),
                c=np.ones_like(cost),
                reg_type="kl",
                numItermax=5000,
                stopThr=1e-12,
                log=True,
            )
            self.log_v = info["logv"]
        self.row_error = abs(plan.sum(1) - a).sum()
        if not np.isfinite(plan).all() or self.row_error > 1e-8 or info["err"][-1] >= 1e-11:
            raise ArithmeticError(f"Unconverged POT plan, n={n}, residual={self.row_error}")
        marginal = plan.sum(0)
        if balanced and abs(marginal - b).sum() > 1e-8:
            raise ArithmeticError("Balanced target residual exceeds tolerance")
        self.cost = np.einsum("ij,ij->", plan, cost)
        self.mass_left = marginal[self.support[:, 0] < 0].sum()
        self.outlier = marginal[self.support[:, 0] > BOUNDARY].sum()

    def probabilities(self, x):
        return softmax(self.log_v - cdist(x, self.support, "sqeuclidean") / (2 * self.eps), axis=1)

    def barycenter(self, x):
        return self.probabilities(x) @ self.support

    def draw(self, x, count, seed):
        rng = np.random.default_rng(seed)
        blocks = []
        for block in np.array_split(x, max(1, (len(x) + 127) // 128)):
            cdf = self.probabilities(block).cumsum(axis=1)
            cdf[:, -1] = 1.0
            u = rng.random((len(block), count))
            blocks.append(self.support[np.stack([r.searchsorted(v) for r, v in zip(cdf, u)])])
        return np.concatenate(blocks)
