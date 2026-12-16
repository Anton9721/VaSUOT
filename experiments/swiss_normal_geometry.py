"""Known corruption and closest-point normal coordinates for the Swiss roll."""

from functools import lru_cache

import numpy as np
import torch
from scipy.spatial import cKDTree

FIRST, LAST = 1.5 * np.pi, 4.5 * np.pi
BINS = 24


class NormalSpiralSampler:
    def __init__(self, sigma, *, device, seed):
        self.sigma = sigma
        self.device = device
        self.rng = torch.Generator(device="cpu").manual_seed(seed)

    def sample(self, batch_size, *, device=None):
        t = FIRST + (LAST - FIRST) * torch.rand(batch_size, generator=self.rng)
        c, s = t.cos(), t.sin()
        curve = torch.stack((t * c, t * s), 1) / 7.5
        normal = (
            torch.stack((s + t * c, t * s - c), 1) / (1 + t.square()).sqrt()[:, None]
        )
        # Draw even at zero noise so paired controls see identical latent positions.
        z = torch.randn((batch_size, 1), generator=self.rng)
        return (curve + self.sigma * z * normal).to(
            self.device if device is None else device
        )

    @property
    def event_dim(self):
        return 2


def frame(t):
    c, s = np.cos(t), np.sin(t)
    position = np.column_stack((t * c, t * s)) / 7.5
    velocity = np.column_stack((c - t * s, s + t * c)) / 7.5
    acceleration = np.column_stack((-2 * s - t * c, 2 * c - t * s)) / 7.5
    return position, velocity, acceleration


@lru_cache(maxsize=1)
def projection_grid():
    t = np.linspace(FIRST, LAST, 8193)
    return t, cKDTree(frame(t)[0])


def project(y):
    y = np.asarray(y, dtype=np.float64)
    tgrid, tree = projection_grid()
    t = tgrid[tree.query(y)[1]]
    for _ in range(3):
        curve, v, acc = frame(t)
        delta = curve - y
        grad = (delta * v).sum(1)
        hess = (v * v + delta * acc).sum(1)
        t = np.clip(t - grad / np.maximum(hess, 1e-10), FIRST, LAST)
    curve, v, _ = frame(t)
    normal = np.column_stack((v[:, 1], -v[:, 0])) / np.linalg.norm(v, axis=1)[:, None]
    return t, ((y - curve) * normal).sum(1), np.linalg.norm(y - curve, axis=1)


def profile(coords, weights=None):
    """Average local normal variance under the uniform latent-angle measure."""
    t, r, dist = coords
    sample = weights is None
    w = np.ones_like(t) if sample else np.asarray(weights)
    if not (np.isfinite(w).all() and (w >= 0).all() and np.isfinite(r).all()):
        raise ValueError("Nonfinite projection or invalid weights")
    interior = (t > FIRST + 1e-8) & (t < LAST - 1e-8)
    bins = np.clip(((t - FIRST) * BINS / (LAST - FIRST)).astype(int), 0, BINS - 1)

    def sums(values):
        return np.bincount(bins[interior], weights=values[interior], minlength=BINS)

    mass = sums(w)
    # Report the uniform-angle score as missing if any segment has no estimate.
    # Dropping such segments would reward a generator that misses a turn.
    valid = mass > int(sample)
    mean = np.divide(sums(w * r), mass, out=np.full(BINS, np.nan), where=mass > 0)
    ss = sums(w * (r - mean[bins]) ** 2)
    variance = np.divide(ss, mass - int(sample), out=np.full(BINS, np.nan), where=valid)
    shares = np.bincount(bins, weights=w, minlength=BINS) / w.sum()
    local = {
        "bin": np.arange(BINS),
        "mean": mean,
        "variance": variance,
        "interior_mass": mass / w.sum(),
        "projected_mass": shares,
    }
    summary = {
        "variance": variance.mean(),
        "bins_evaluable": int(valid.sum()),
        "min_bin_mass": (mass / w.sum()).min(),
        "mean_abs_bias": np.abs(mean).mean(),
        "coverage_tv": 0.5 * np.abs(shares - 1 / BINS).sum(),
        "endpoint_fraction": w[~interior].sum() / w.sum(),
        "rms_distance": np.sqrt(np.average(dist**2, weights=w)),
        "tail_fraction": np.average(dist > 0.28, weights=w),
    }
    return summary, local
