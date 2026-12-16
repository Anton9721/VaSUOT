"""Product-grid POT reference for a mixture with a common vertical marginal."""
from dataclasses import dataclass

import numpy as np
import ot
from scipy.special import softmax
from scipy.stats import norm

from experiments.gaussian_to_swiss_roll.training import SIGMA, SOURCE, TARGET


@dataclass
class Axis:
    grid: np.ndarray
    plan: np.ndarray
    log_v: np.ndarray
    row_error: float


class Reference:
    def __init__(self, eps, tau, cells=128, extent=5.0):
        self.eps = eps
        dx = 2 * extent / cells
        grid = -extent + (np.arange(cells) + 0.5) * dx
        cost = 0.5 * (grid[:, None] - grid) ** 2
        self.axes = []
        for d in range(2):
            def masses(means, weights):
                values = sum(w * norm.pdf(grid, loc=mu[d], scale=SIGMA)
                             for mu, w in zip(means, weights))
                return values / values.sum()
            a = masses(SOURCE, [0.5, 0.5])
            b = masses(TARGET, [0.9, 0.1])
            # c=1 implements counting-measure entropy. Uniform cell volumes add
            # only a constant because the source fixes total plan mass at one.
            plan, log = ot.unbalanced.sinkhorn_unbalanced(
                a, b, cost, eps, (np.inf, tau), reg_type="kl", c=np.ones_like(cost),
                log=True, numItermax=10000, stopThr=1e-12)
            row_error = abs(plan.sum(1) - a).sum()
            if not np.isfinite(plan).all() or row_error > 1e-9 or log["err"][-1] >= 1e-12:
                raise ArithmeticError("POT reference has not converged")
            self.axes.append(Axis(grid, plan, log["logv"], row_error))
        self.mass_left = self.axes[0].plan[:, grid < 0].sum()
        self.cost = sum((a.plan * cost).sum() for a in self.axes)

    def probabilities(self, x):
        # Extend POT's learned target scaling to arbitrary, held-out sources.
        return [softmax(a.log_v - (x[:, d, None] - a.grid)**2 / (2*self.eps), axis=1)
                for d, a in enumerate(self.axes)]

    def barycenter(self, x):
        return np.stack([p @ a.grid for p, a in zip(self.probabilities(x), self.axes)], axis=1)

    def draw(self, x, count, seed):
        rng = np.random.default_rng(seed)
        result = []
        for p, a in zip(self.probabilities(x), self.axes):
            cdf = p.cumsum(axis=1)
            cdf[:, -1] = 1.0
            u = rng.random((len(x), count))
            indices = np.stack([row.searchsorted(v) for row, v in zip(cdf, u)])
            result.append(a.grid[indices])
        return np.stack(result, axis=-1)
