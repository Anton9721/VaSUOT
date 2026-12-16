"""Swiss-roll regional mass on the archived SU-VarEOT penalty sweep."""

from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.special import ndtr, roots_hermitenorm

from experiments.gaussian_to_swiss_roll.synthetic_suite import NOISE, SEEDS, SU, SWISS, Run, artifact_dir, samplers
from experiments.gaussian_to_swiss_roll.transport_validation import chain, load

TAUS = (0.25, 1.0, 4.0)
N_CHAINS, N_TARGET = 8192, 200000
WIDTH = 0.16
FIRST, LAST = 1.5 * np.pi, 4.5 * np.pi
OUTPUT = artifact_dir(SWISS) / "results/study"
PRIMARY = ("off_band", "between_turns", "upper_right")


def centerline(t):
    return np.column_stack((t * np.cos(t), t * np.sin(t))) / 7.5


@lru_cache(maxsize=1)
def curve_tree():
    return cKDTree(centerline(np.linspace(FIRST, LAST, 4096)))


def interturn_geometry(points):
    x, y = np.asarray(points).T
    dist = curve_tree().query(points)[0]
    inner = FIRST + (np.arctan2(y, x) - FIRST) % (2 * np.pi)
    outer = inner + 2 * np.pi
    radius = np.hypot(x, y)
    between = (outer <= LAST) & (radius > inner / 7.5) & (radius < outer / 7.5)
    return between, dist


def regions(points):
    x, y = np.asarray(points).T
    between, dist = interturn_geometry(points)
    off = dist >= WIDTH
    return dict(
        off_band=off,
        between_turns=between & off,
        upper_right=(x > 2) & (y > 1),
        off_band_010=dist >= 0.10,
        off_band_024=dist >= 0.24,
    )


def observed(points, method, seed, tau=np.nan):
    return [
        dict(
            method=method,
            seed=seed,
            tau=tau,
            region=name,
            n=len(points),
            count=int(mask.sum()),
            probability=mask.mean(),
        )
        for name, mask in regions(points).items()
    ]


def sample():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    draws = {}
    rows = []
    for seed in SEEDS:
        source, target = samplers(SWISS, NOISE, 61_000_000 + seed, "cpu")
        x = source.sample(N_CHAINS)
        y = target.sample(N_TARGET)
        rows += observed(x, "source", seed) + observed(y, "target", seed)
        if seed == 42:
            draws["target"] = y[:2048].numpy()
        for tau in TAUS:
            r = Run(method=SU, seed=seed, tau=tau)
            net, _ = load(SWISS, r)
            endpoints = (
                chain(
                    net.to(device), r, x.to(device), 1, 0.0025, 3200, 62_000_000 + seed
                )
                .cpu()[:, 0]
                .numpy()
            )
            rows += observed(endpoints, "ULA", seed, tau)
            if seed == 42:
                draws[f"tau{tau:g}"] = endpoints[:2048]
            print(
                "ULA",
                seed,
                tau,
                [(row["region"], row["count"]) for row in rows[-5:-2]],
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUTPUT / "region_counts.csv", index=False)
    np.savez_compressed(OUTPUT / "region_examples.npz", **draws)


def marginal(weights, axis, order):
    """Integrate the normalized Gibbs rows against the standard Gaussian source."""
    x, w = roots_hermitenorm(order)
    w = w / w.sum()
    kernel = np.exp(-0.5 * (x[:, None] - axis[None, :]) ** 2)
    partitions = kernel @ weights @ kernel.T
    result = weights * (kernel.T @ (np.outer(w, w) / partitions) @ kernel)
    np.testing.assert_allclose(result.sum(), 1.0, atol=2e-12)
    return result


def integrate():
    torch.set_num_threads(2)
    rows = []
    for cells, extent, orders in (
        (240, 6.0, (48,)),
        (480, 6.0, (48, 72)),
        (640, 8.0, (72,)),
    ):
        axis = -extent + (np.arange(cells) + 0.5) * 2 * extent / cells
        nodes = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
        masks = regions(nodes)
        for seed in SEEDS:
            for tau in TAUS:
                net, _ = load(SWISS, Run(method=SU, seed=seed, tau=tau))
                with torch.no_grad():
                    values = torch.cat(
                        [
                            net(piece)
                            for piece in torch.from_numpy(nodes).float().split(4096)
                        ]
                    )
                log_weight = -tau * values.numpy().reshape(cells, cells).astype(float)
                weights = np.exp(log_weight - log_weight.max())
                for order in orders:
                    mass = marginal(weights, axis, order).ravel()
                    for name, mask in masks.items():
                        rows.append(
                            dict(
                                seed=seed,
                                tau=tau,
                                cells=cells,
                                extent=extent,
                                order=order,
                                region=name,
                                probability=mass[mask].sum(),
                            )
                        )
        print("grid", cells, extent, orders, flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "region_quadrature.csv", index=False)


def target_corner(n=65536):
    t = FIRST + (np.arange(n) + 0.5) * (LAST - FIRST) / n
    xy = centerline(t)
    return np.mean(
        ndtr((xy[:, 0] - 2) / (NOISE / 7.5)) * ndtr((xy[:, 1] - 1) / (NOISE / 7.5))
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("sample", "integrate"))
    if parser.parse_args().stage == "sample":
        sample()
    else:
        integrate()
