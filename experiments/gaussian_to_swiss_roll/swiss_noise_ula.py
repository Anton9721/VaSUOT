"""Finite-step ULA tests for paired clean and noisy Swiss-roll checkpoints."""

import argparse

import numpy as np
import pandas as pd
import torch
from experiments.gaussian_to_swiss_roll.light_benchmark import LIGHT, fit
from experiments.gaussian_to_swiss_roll.swiss_noise_density import low_density
from experiments.gaussian_to_swiss_roll.swiss_normal_geometry import FIRST, LAST, frame, profile, project
from experiments.gaussian_to_swiss_roll.swiss_normal_noise import (
    BAL,
    DATA,
    LEVELS,
    NORMAL_SPIRAL,
    SEEDS,
    SU,
    directory,
    run_config,
)
from experiments.gaussian_to_swiss_roll.swiss_plan_figures import anchor_indices
from experiments.gaussian_to_swiss_roll.synthetic_suite import potential_model, samplers

from vasuot.inference import ULASampler

RESULTS = DATA / "ula_test"
METHODS = (SU, BAL, LIGHT)
MAIN = 0.000025
DEFAULT = 0.0025
CHECK = MAIN / 2
N = 2048
# Validate step halving on separate sources; paired primary results use the test split.
SETTINGS = {"default": DEFAULT, "small": MAIN, "validation": MAIN, "half": CHECK}


def checkpoint_score(method, seed, sigma, sources):
    """Use the frozen conditional score for each checkpoint at the shared inputs."""
    run = run_config(method, seed)
    folder = directory(sigma)
    if method == LIGHT:
        if not (folder / f"light_seed{seed}.pt").is_file():
            raise FileNotFoundError("Run U-LightOT training before testing")
        model, _ = fit(NORMAL_SPIRAL, seed, folder, None, target_tau=4, components=20)
        model.eval().requires_grad_(False)
        eps = float(model.epsilon)
        # Exponential tilting by x adds x / epsilon to the target mixture score.
        covariance = (eps * model.get_S()).float().to(sources.device)
        centers = model.get_r().float().to(sources.device)
        log_weights = (
            model.get_log_alpha().float().to(sources.device)
            - covariance.log().sum(-1) / 2
        )
        precision = covariance.reciprocal()

        def score(state):
            offsets = centers[None, :, :] - state
            component_scores = offsets * precision
            log_prob = log_weights - (offsets * component_scores).sum(-1) / 2
            return sources[:, None, :] / eps + (
                log_prob.softmax(-1)[:, :, None] * component_scores
            ).sum(1, keepdim=True)

        # Verify against autograd through the authors' log-density in double precision.
        y = sources[:64].detach().cpu().double().requires_grad_(True)
        reference = (
            torch.autograd.grad(model.get_potential(y).sum(), y)[0] + y.detach() / eps
        )
        with torch.no_grad():
            candidate = score(sources[:, None, :])[:64, 0].cpu()
        torch.testing.assert_close(candidate, reference.float(), atol=0.002, rtol=2e-4)
        return score

    saved = torch.load(
        folder / (run.key + ".pt"), weights_only=True, map_location="cpu"
    )
    model = potential_model(run).eval().requires_grad_(False)
    model.load_state_dict(saved["potential"])
    model.to(sources.device)
    potential = (lambda y: -model(y)) if method == BAL else model
    sampler = ULASampler(eps=run.eps, tau=run.tau, step_size=MAIN, num_steps=1)
    return lambda state: sampler.score(state, sources, potential)


def ula_checkpoints(score, sources, eta, rng_seed):
    """Replay the ordinary ULA update in blocks with independent Gaussian increments."""
    block = 8
    rng = torch.Generator(device=sources.device).manual_seed(rng_seed)
    state = sources[:, None, :].clone()
    draws = torch.empty((block, *state.shape), device=sources.device)
    scale = (2 * eta) ** 0.5

    def advance(y, z):
        return y + eta * score(y) + scale * z

    # Capture contains only deterministic updates. Refreshed draws come from the named generator.
    draws.zero_()
    for _ in range(3):
        advance(state, draws[0])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = state
        for z in draws.unbind():
            y = advance(y, z)
        state.copy_(y)
    state.copy_(sources[:, None, :])
    # Regression check against an uncaptured block under identical innovations.
    draws.normal_(generator=rng)
    y = state.clone()
    for z in draws.unbind():
        y = advance(y, z)
    graph.replay()
    torch.testing.assert_close(state, y, rtol=2e-6, atol=1e-6)
    state.copy_(sources[:, None, :])
    rng.manual_seed(rng_seed)
    previous = 0
    for horizon in (2, 4, 8):
        steps = round(horizon / eta)
        assert (steps - previous) % block == 0
        for _ in range((steps - previous) // block):
            draws.normal_(generator=rng)
            graph.replay()
        yield steps, state[:, 0].detach().cpu().numpy().copy()
        previous = steps


def evaluate(method, seed, sigma, setting):
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"{setting}_{method}_{seed}_{'clean' if sigma == 0 else 'noisy'}"
    outfile = RESULTS / (tag + ".csv")
    if outfile.exists():
        return
    validation = setting in ("half", "validation")
    n = 1024 if validation else N
    offset = 92_000_000 if validation else 91_000_000
    src, tgt = samplers(NORMAL_SPIRAL, sigma, offset + seed, "cpu")
    x = src.sample(n)
    target = tgt.sample(131072).numpy()
    target_result, _ = profile(project(target))
    anchors = x[anchor_indices(x.numpy())]
    inputs = torch.cat((x, anchors.repeat_interleave(10, dim=0))).cuda()
    score = checkpoint_score(method, seed, sigma, inputs)
    rows = []
    for steps, draw in ula_checkpoints(
        score, inputs, SETTINGS[setting], offset + 100000 + seed
    ):
        cloud = draw[:n]
        stats, local = profile(project(cloud))
        minimum = int(np.rint(local["interior_mass"].min() * n))
        rows.append(
            dict(
                method=method,
                seed=seed,
                sigma=sigma,
                setting=setting,
                n=n,
                eta=SETTINGS[setting],
                steps=steps,
                time=round(steps * SETTINGS[setting]),
                min_bin_count=minimum,
                target_variance=target_result["variance"],
                **stats,
            )
        )
        if round(steps * SETTINGS[setting]) == 8:
            rows[-1]["low_density"] = low_density(cloud).mean()
            rows[-1]["target_low_density"] = low_density(target).mean()
            pd.DataFrame(local).to_csv(RESULTS / (tag + "_profile.csv"), index=False)
            if setting == "small" and seed == SEEDS[0]:
                np.savez_compressed(
                    RESULTS / (tag + ".npz"),
                    cloud=cloud,
                    conditional=draw[n:].reshape(5, 10, 2),
                    source=x.numpy(),
                    target=target[:2048],
                )
    tmp = outfile.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(outfile)
    print(
        tag,
        "bins",
        stats["bins_evaluable"],
        "min",
        minimum,
        "variance",
        stats["variance"],
        flush=True,
    )


def normal_curvature():
    """Directional Hessian of -log q on the noiseless curve, independent of source."""
    positions, velocity, _ = frame(np.linspace(FIRST, LAST, 1500))
    normals = np.column_stack((velocity[:, 1], -velocity[:, 0]))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    y = torch.tensor(positions, dtype=torch.float64, requires_grad=True)
    normal = torch.tensor(normals, dtype=y.dtype)
    rows = []
    for method in (SU, BAL):
        for seed in SEEDS:
            run = run_config(method, seed)
            for sigma in LEVELS:
                state = torch.load(
                    directory(sigma) / (run.key + ".pt"),
                    weights_only=True,
                    map_location="cpu",
                )
                model = potential_model(run).eval().double().requires_grad_(False)
                model.load_state_dict(state["potential"])
                factor = run.tau if method == SU else -1
                grad = torch.autograd.grad(model(y).sum(), y, create_graph=True)[0]
                hess_n = torch.autograd.grad((grad * normal).sum(), y)[0]
                curvature = (
                    1 + factor * (normal * hess_n).sum(1)
                ).detach().numpy() / run.eps
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "sigma": sigma,
                        "median": np.median(curvature),
                        "maximum": np.max(curvature),
                        "fraction_over_euler_limit": np.mean(DEFAULT * curvature > 2),
                    }
                )
    pd.DataFrame(rows).to_csv(RESULTS / "normal_curvature.csv", index=False)


def aggregate():
    normal_curvature()
    frames = []
    for setting in SETTINGS:
        for seed in SEEDS if setting in ("default", "small") else SEEDS[:1]:
            for method in METHODS:
                for sigma in LEVELS:
                    tag = f"{setting}_{method}_{seed}_{'clean' if sigma == 0 else 'noisy'}"
                    frames.append(pd.read_csv(RESULTS / (tag + ".csv")))
    d = pd.concat(frames, ignore_index=True)
    assert not d.duplicated(["method", "seed", "sigma", "setting", "time"]).any()
    assert (
        d.groupby(["seed", "sigma", "setting", "time"]).target_variance.nunique().max()
        == 1
    )
    d.to_csv(RESULTS / "runs.csv", index=False)
    pairs = []
    for keys, group in d.groupby(["method", "seed", "setting", "time"]):
        a, b = group.sort_values("sigma").itertuples(index=False)
        delta = b.variance - a.variance
        pairs.append(
            {
                "method": keys[0],
                "seed": keys[1],
                "setting": keys[2],
                "time": keys[3],
                "eta": a.eta,
                "steps": a.steps,
                "n": a.n,
                "bins_clean": a.bins_evaluable,
                "bins_noisy": b.bins_evaluable,
                "clean": a.variance,
                "noisy": b.variance,
                "delta": delta,
                "target_delta": b.target_variance - a.target_variance,
                "response": delta / (b.target_variance - a.target_variance),
                "min_count": min(a.min_bin_count, b.min_bin_count),
            }
        )
    paired = pd.DataFrame(pairs)
    paired.to_csv(RESULTS / "paired.csv", index=False)
    primary = paired.query("setting == 'small' and time == 8").copy()
    primary["response_pct"] = 100 * primary.response
    primary.to_csv(RESULTS / "primary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=(*SETTINGS, "aggregate"))
    p.add_argument("--method", choices=METHODS)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.stage == "aggregate":
        aggregate()
    else:
        for seed in SEEDS if args.stage in ("default", "small") else SEEDS[:1]:
            for method in (args.method,) if args.method else METHODS:
                for sigma in LEVELS:
                    evaluate(method, seed, sigma, args.stage)
