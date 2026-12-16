"""Secondary low-density score calibrated using independent clean Swiss-roll data."""

from functools import lru_cache

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.special import logsumexp
from experiments.gaussian_to_swiss_roll.swiss_normal_geometry import NormalSpiralSampler


def clean(n, seed):
    return (
        NormalSpiralSampler(0, device="cpu", seed=seed).sample(n).numpy().astype(float)
    )


def terms(x, weights, means, covs):
    values = np.empty((len(x), len(means)))
    precision = np.linalg.inv(covs)
    constants = np.log(weights) - np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(covs)[1]
    for j, (mu, p) in enumerate(zip(means, precision)):
        dx, dy = (x - mu).T
        values[:, j] = constants[j] - 0.5 * (
            p[0, 0] * dx**2 + 2 * p[0, 1] * dx * dy + p[1, 1] * dy**2
        )
    return values


def logdensity(x, params):
    return np.concatenate(
        [
            logsumexp(terms(b, *params), axis=1)
            for b in np.array_split(x, max(1, (len(x) + 8191) // 8192))
        ]
    )


@lru_cache(maxsize=1)
def reference():
    x = clean(12288, 85_000_001)
    k = 24
    _, labels = kmeans2(x, k, iter=40, minit="++", seed=428)
    resp = np.eye(k)[labels]
    reg = (0.03**2) * np.eye(2)
    prev = -np.inf
    for it in range(1, 501):
        n = resp.sum(0)
        weights = n / len(x)
        means = (resp.T @ x) / n[:, None]
        covs = []
        for j, mu in enumerate(means):
            dx = x - mu
            covs.append(((dx.T * resp[:, j]) @ dx) / n[j] + reg)
        params = (weights, means, np.array(covs))
        logjoint = terms(x, *params)
        lp = logsumexp(logjoint, axis=1)
        if abs(lp.mean() - prev) < 1e-5:
            break
        prev = lp.mean()
        resp = np.exp(logjoint - lp[:, None])
    else:
        raise ArithmeticError("Clean reference GMM did not stabilize")
    cutoff = np.quantile(logdensity(clean(65536, 85_000_002), params), 0.05)
    return params, cutoff, it


@lru_cache(maxsize=1)
def stored_reference():
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    from experiments.gaussian_to_swiss_roll.synthetic_suite import SWISS, artifact_dir

    folder = artifact_dir(SWISS) / "results/normal_noise"
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "clean_gmm.npz"
    if file.exists():
        with np.load(file) as s:
            return (s["weights"], s["means"], s["covariances"]), s["cutoff"].item()
    params, cutoff, it = reference()
    with NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as tmp:
        np.savez(
            tmp,
            weights=params[0],
            means=params[1],
            covariances=params[2],
            cutoff=cutoff,
            iterations=it,
        )
    Path(tmp.name).replace(file)
    return params, cutoff


def low_density(x):
    params, cutoff = stored_reference()
    return logdensity(np.asarray(x), params) < cutoff
