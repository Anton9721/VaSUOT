"""Paired clean/noisy normal-variance experiment on the analytic Swiss roll."""

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from experiments.gaussian_to_swiss_roll.light_benchmark import LIGHT, fit, native_reference
from experiments.gaussian_to_swiss_roll.swiss_normal_geometry import project
from experiments.gaussian_to_swiss_roll.synthetic_suite import (
    BAL,
    NORMAL_SPIRAL,
    SEEDS,
    SU,
    SWISS,
    Run,
    artifact_dir,
    potential_model,
    samplers,
    train_long,
)
from experiments.gaussian_to_swiss_roll.transport_validation import chain

LEVELS = (0.0, 0.14)
METHODS = (SU, BAL, LIGHT)
ROOT = artifact_dir(SWISS)
DATA = ROOT / "results/normal_noise"
MODELS = ROOT / "models/normal_noise"
NEURAL_STEPS = 12000
N = 8192


def directory(sigma):
    d = MODELS / ("clean" if sigma == 0 else "noisy")
    d.mkdir(exist_ok=True, parents=True)
    return d


@lru_cache(maxsize=2)
def reference(sigma):
    # A finite-grid validation reference also works for the singular clean curve.
    _, target = samplers(NORMAL_SPIRAL, sigma, 82_000_000, "cpu")
    y = target.sample(524288).numpy()
    counts = np.histogram2d(y[:, 0], y[:, 1], bins=96, range=[[-6, 6], [-6, 6]])[0]
    assert counts.sum() == len(y)
    return native_reference(SWISS, target_tau=4, target_weights=counts)


def run_config(method, seed):
    return Run(method=method, seed=seed, tau=4 if method == SU else 1)


def train(method, seed, sigma):
    d = directory(sigma)
    if method == LIGHT:
        fit(
            NORMAL_SPIRAL,
            seed,
            d,
            reference(sigma),
            target_tau=4,
            components=20,
            noise=sigma,
            steps=40000,
            restart_at=20000,
        )
    else:
        train_long(
            NORMAL_SPIRAL,
            run_config(method, seed),
            sigma,
            output_dir=d,
            stop_at=NEURAL_STEPS,
        )


@lru_cache(maxsize=2)
def grid_geometry(cells):
    axis = -6 + (np.arange(cells) + 0.5) * 12 / cells
    points = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    return axis, points, project(points)


def evaluate(method, seed, sigma):
    from experiments.gaussian_to_swiss_roll.swiss_normal_geometry import profile
    from experiments.gaussian_to_swiss_roll.swiss_plan_figures import anchor_indices
    from experiments.gaussian_to_swiss_roll.swiss_region_mass import marginal

    from vasuot.metrics import energy_distance

    DATA.mkdir(parents=True, exist_ok=True)
    tag = ("clean" if sigma == 0 else "noisy") + "_" + method + "_" + str(seed)
    outfile = DATA / (tag + ".csv")
    if outfile.is_file() and "bins_evaluable" in pd.read_csv(outfile, nrows=0).columns:
        return
    src, tgt = samplers(NORMAL_SPIRAL, sigma, 81_000_000 + seed, "cpu")
    x = src.sample(N)
    target = tgt.sample(131072)
    _, clean_sampler = samplers(NORMAL_SPIRAL, 0, 81_000_000 + seed, "cpu")
    clean = clean_sampler.sample(131072)
    anchors = x[anchor_indices(x.numpy())]
    inputs = (
        torch.cat([x, anchors.repeat_interleave(10, dim=0)]) if seed == SEEDS[0] else x
    )
    run = run_config(method, seed)
    folder = directory(sigma)
    summary = []
    locals_ = []

    def record(label, coords, weights=None, **extra):
        vals, local = profile(coords, weights)
        meta = {"method": method, "seed": seed, "sigma": sigma, "estimator": label}
        summary.append(dict(**meta, **vals, **extra))
        locals_.append(pd.DataFrame(dict(**meta, **local)))

    record("target", project(target))
    if method == LIGHT:
        if not (folder / f"light_seed{seed}.pt").is_file():
            raise FileNotFoundError("Run training before evaluation")
        model, state = fit(
            NORMAL_SPIRAL, seed, folder, None, target_tau=4, components=20
        )
        h = state["history"][-1]
        fitdiag = {"steps": h["step"], "native_excess": h["reference_excess"]}
        torch.manual_seed(81_100_000 + seed)
        draw = model(inputs.double()).float().detach().numpy()
    else:
        state = torch.load(
            folder / (run.key + ".pt"), weights_only=True, map_location="cpu"
        )
        model = potential_model(run).eval().requires_grad_(False)
        model.load_state_dict(state["potential"])
        rec = state["record"]
        fitdiag = {
            "steps": rec["steps"],
            "stable": bool(rec["stable"]),
            "last_tv": rec["validation"][-1]["tv"],
        }
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)

        def sample(batch, eta, steps):
            return (
                chain(model, run, batch.to(device), 1, eta, steps, 81_100_000 + seed)[
                    :, 0
                ]
                .cpu()
                .numpy()
            )

        draw = sample(inputs, 0.0025, 3200)
        # Match integration time at half the step, and compare against the integrated conditional law.
        refined = sample(x, 0.00125, 6400)
        record("half_step", project(refined))
        model.cpu()
        for cells in (240, 480):
            axis, nodes, coords = grid_geometry(cells)
            g = (
                torch.cat(
                    [
                        model(piece)
                        for piece in torch.from_numpy(nodes).float().split(2048)
                    ]
                )
                .numpy()
                .astype(float)
            )
            g = g.reshape(cells, cells) * (-run.tau if method == SU else 1)
            w = marginal(np.exp(g - g.max()), axis, 72)
            record(f"grid{cells}", coords, w.ravel())
    cloud = draw[:N]
    record(
        "inference",
        project(cloud),
        ed_clean=energy_distance(cloud[:2048], clean[:2048]),
        ed_target=energy_distance(cloud[:2048], target[:2048]),
        **fitdiag,
    )
    if seed == SEEDS[0]:
        np.savez_compressed(
            DATA / (tag + "_examples.npz"),
            source=x.numpy(),
            target=target[:2048].numpy(),
            cloud=cloud,
            conditional=draw[N:].reshape(5, 10, 2),
        )
    pd.concat(locals_).to_csv(DATA / (tag + "_profile.csv"), index=False)
    tmp = outfile.with_suffix(".tmp")
    pd.DataFrame(summary).to_csv(tmp, index=False)
    tmp.replace(outfile)
    print(tag, summary[-1]["variance"], flush=True)


def learned(method, seed, sigma):
    """Estimate the fitted law independently of the deployed ULA chain."""
    from scipy.spatial.distance import cdist
    from scipy.special import softmax
    from experiments.gaussian_to_swiss_roll.swiss_noise_density import low_density
    from experiments.gaussian_to_swiss_roll.swiss_normal_geometry import profile
    from experiments.gaussian_to_swiss_roll.swiss_plan_figures import anchor_indices
    from experiments.gaussian_to_swiss_roll.swiss_region_mass import marginal

    DATA.mkdir(parents=True, exist_ok=True)
    tag = ("clean" if sigma == 0 else "noisy") + "_" + method + "_" + str(seed)
    outfile = DATA / (tag + "_law.csv")
    if outfile.is_file() and "gmm_low_density" in pd.read_csv(outfile, nrows=0).columns:
        return
    src, tgt = samplers(NORMAL_SPIRAL, sigma, 81_000_000 + seed, "cpu")
    x = src.sample(N).numpy()
    target = tgt.sample(131072).numpy()
    anchors = x[anchor_indices(x)]
    run = run_config(method, seed)
    folder = directory(sigma)
    if method == LIGHT:
        if not (folder / f"light_seed{seed}.pt").is_file():
            raise FileNotFoundError("Run training before evaluation")
        model, _ = fit(NORMAL_SPIRAL, seed, folder, None, target_tau=4, components=20)
        src, _ = samplers(NORMAL_SPIRAL, sigma, 84_000_000 + seed, "cpu")
        torch.manual_seed(84_100_000 + seed)
        cloud = model(src.sample(131072).double()).float().detach().numpy()
        metrics, local = profile(project(cloud))
        metrics["gmm_low_density"] = low_density(cloud).mean()
        cond = (
            model(torch.from_numpy(anchors).repeat_interleave(10, dim=0).double())
            .float()
            .detach()
            .numpy()
            .reshape(5, 10, 2)
        )
    else:
        state = torch.load(
            folder / (run.key + ".pt"), weights_only=True, map_location="cpu"
        )
        model = potential_model(run).eval().requires_grad_(False)
        model.load_state_dict(state["potential"])
        axis, nodes, coords = grid_geometry(720)
        g = (
            torch.cat(
                [model(piece) for piece in torch.from_numpy(nodes).float().split(2048)]
            )
            .numpy()
            .astype(float)
            .ravel()
        )
        g *= -run.tau if method == SU else 1
        w = marginal(np.exp(g - g.max()).reshape(len(axis), -1), axis, 72)
        metrics, local = profile(coords, w.ravel())
        rng = np.random.default_rng(84_100_000 + seed)
        cloud = nodes[rng.choice(len(nodes), size=N, p=w.ravel())]
        ps = softmax(g - 0.5 * cdist(anchors, nodes, "sqeuclidean"), axis=1)
        cond = np.array([nodes[rng.choice(len(nodes), size=10, p=p)] for p in ps])
        metrics["gmm_low_density"] = w.ravel() @ low_density(nodes)
        metrics["boundary_mass"] = w[
            np.maximum(*np.meshgrid(abs(axis), abs(axis), indexing="ij")) > 5.85
        ].sum()
    metrics["target_low_density"] = low_density(target).mean()
    meta = {"method": method, "seed": seed, "sigma": sigma, "estimator": "learned_law"}
    if seed == SEEDS[0]:
        np.savez_compressed(
            DATA / (tag + "_law_examples.npz"),
            source=x,
            target=target[:2048],
            cloud=cloud[:N],
            conditional=cond,
        )
    pd.DataFrame(dict(**meta, **local)).to_csv(
        DATA / (tag + "_law_profile.csv"), index=False
    )
    tmp = outfile.with_suffix(".tmp")
    pd.DataFrame([dict(**meta, **metrics)]).to_csv(tmp, index=False)
    tmp.replace(outfile)


def clean_chain_check():
    """Exploratory stiff-chain diagnostic on validation sources at seed 42."""
    from experiments.gaussian_to_swiss_roll.swiss_normal_geometry import profile

    seed = SEEDS[0]
    src, _ = samplers(NORMAL_SPIRAL, 0.0, 86_000_000 + seed, "cpu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = src.sample(2048).to(device)
    rows = []
    for method in METHODS[:2]:
        run = run_config(method, seed)
        state = torch.load(
            directory(0.0) / (run.key + ".pt"), weights_only=True, map_location="cpu"
        )
        model = potential_model(run).eval().requires_grad_(False)
        model.load_state_dict(state["potential"])
        model.to(device)
        for eta, checkpoints in ((0.0025, (3200,)), (0.0001, (20000, 40000, 80000))):

            def observe(step, points, checkpoints=checkpoints, method=method, eta=eta):
                if step in checkpoints:
                    scores, _ = profile(project(points[:, 0].detach().cpu().numpy()))
                    rows.append(
                        dict(method=method, seed=seed, eta=eta, steps=step, **scores)
                    )

            chain(model, run, x, 1, eta, max(checkpoints), 86_100_000 + seed, observe)
    pd.DataFrame(rows).to_csv(DATA / "clean_chain_validation.csv", index=False)


def summarize():
    rows = []
    profiles = []
    for seed in SEEDS:
        for sigma in LEVELS:
            for method in METHODS:
                prefix = (
                    ("clean" if sigma == 0 else "noisy")
                    + "_"
                    + method
                    + "_"
                    + str(seed)
                )
                for variant in ("", "_law"):
                    rows.append(pd.read_csv(DATA / (prefix + variant + ".csv")))
                    profiles.append(
                        pd.read_csv(DATA / (prefix + variant + "_profile.csv"))
                    )
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(DATA / "measurements.csv", index=False)
    pd.concat(profiles, ignore_index=True).to_csv(DATA / "profiles.csv", index=False)
    out = []
    for (m, seed), g in d.groupby(["method", "seed"]):
        control = g.query('estimator=="target"').set_index("sigma").variance
        for est, h in g[g.estimator != "target"].groupby("estimator"):
            v = h.set_index("sigma").variance
            delta = v[LEVELS[1]] - v[0]
            out.append(
                {
                    "method": m,
                    "seed": seed,
                    "estimator": est,
                    "clean_variance": v[0],
                    "noisy_variance": v[LEVELS[1]],
                    "added_variance": delta,
                    "response": delta / (control[LEVELS[1]] - control[0]),
                    "absolute_ratio": v[LEVELS[1]] / control[LEVELS[1]],
                }
            )
    pd.DataFrame(out).to_csv(DATA / "retention.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=(*METHODS, "summarize", "validate-clean-ula"))
    p.add_argument("seeds", type=int, nargs="*")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--law", action="store_true")
    p.add_argument("--sigma", type=float, choices=LEVELS)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.method == "validate-clean-ula":
        clean_chain_check()
    elif a.method == "summarize":
        summarize()
    else:
        for seed in a.seeds or SEEDS:
            for sigma in LEVELS if a.sigma is None else (a.sigma,):
                (learned if a.law else evaluate if a.evaluate else train)(
                    a.method, seed, sigma
                )
