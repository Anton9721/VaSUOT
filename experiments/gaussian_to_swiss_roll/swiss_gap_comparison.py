"""Frozen three-method comparison on the Swiss-roll interturn probability."""

import argparse

import numpy as np
import pandas as pd
import torch

from experiments.gaussian_to_swiss_roll.light_benchmark import LIGHT, fit, native_reference
from experiments.gaussian_to_swiss_roll.synthetic_suite import (
    BAL,
    SU,
    SWISS,
    NOISE,
    SEEDS,
    Run,
    artifact_dir,
    samplers,
    train_long,
)
from experiments.gaussian_to_swiss_roll.swiss_region_mass import WIDTH, interturn_geometry, marginal
from experiments.gaussian_to_swiss_roll.transport_validation import chain, load

# Frozen before evaluating any of the new runs. Previous study seeds are exploratory.
CONFIRM = (1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049)
MATCHED = "U-LightOT-tau4"
METHODS = (SU, BAL, LIGHT, MATCHED)
TASK = artifact_dir(SWISS)
OUT = TASK / "results/study/gap_comparison"
LIGHT_DIR = TASK / "models/light/components20"
N, NT = 8192, 200000
CUTS = (0.10, WIDTH, 0.24)


def config(method, seed):
    return Run(method=method, seed=seed, tau=4 if method == SU else 1)


def light_dir(method):
    return LIGHT_DIR if method == LIGHT else LIGHT_DIR.parent / "components20_target4"


def train(seed, method):
    torch.set_num_threads(1)
    if method in (LIGHT, MATCHED):
        folder = light_dir(method)
        tau = 4 if method == MATCHED else 1
        folder.mkdir(exist_ok=True, parents=True)
        if not (folder / f"light_seed{seed}.pt").is_file():
            fit(
                SWISS,
                seed,
                folder,
                native_reference(SWISS, target_tau=tau),
                components=20,
                target_tau=tau,
            )
    else:
        train_long(SWISS, config(method, seed), NOISE)


def event_masks(points):
    between, dist = interturn_geometry(points)
    return {width: between & (dist >= width) for width in CUTS}


def evaluate(seed, method):
    """Use one fresh paired test set per training and save only completed evaluations."""
    from vasuot.metrics import energy_distance, transport_cost

    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / f"{method}_{seed}.csv"
    if file.exists():
        return
    src, tgt = samplers(SWISS, NOISE, 70_000_000 + seed, "cpu")
    x = src.sample(N)
    y = tgt.sample(NT)
    target = event_masks(y)
    rows = []

    def record(width, estimator, probability, n=None, count=None, ed=None, cost=None):
        target_count = int(target[width].sum())
        target_p = target_count / NT
        rows.append(
            dict(
                training_seed=seed,
                cohort="confirm" if seed in CONFIRM else "pilot",
                method=method,
                width=width,
                estimator=estimator,
                n=n,
                count=count,
                probability=probability,
                target_n=NT,
                target_count=target_count,
                target_probability=target_p,
                absolute_error_pp=100 * abs(probability - target_p),
                energy=ed,
                cost=cost,
            )
        )

    def record_samples(points, estimator, primary=False):
        ed = energy_distance(points[:2048], y[:2048]) if primary else None
        cost = transport_cost(x, points) if primary else None
        for width, mask in event_masks(points).items():
            record(width, estimator, mask.mean(), len(mask), int(mask.sum()), ed, cost)

    if method in (SU, BAL):
        run = config(method, seed)
        net, _ = load(SWISS, run)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        endpoints = chain(
            net.to(device), run, x.to(device), 1, 0.0025, 3200, 71_000_000 + seed
        ).cpu()[:, 0]
        record_samples(endpoints, "inference", True)
        net.cpu()
        for cells in (240, 480):
            axis = -6 + (np.arange(cells) + 0.5) * 12 / cells
            nodes = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(
                -1, 2
            )
            with torch.no_grad():
                value = torch.cat(
                    [
                        net(piece)
                        for piece in torch.from_numpy(nodes).float().split(4096)
                    ]
                )
            logweight = value.double().numpy().reshape(cells, cells) * (
                -run.tau if method == SU else 1
            )
            mass = marginal(np.exp(logweight - logweight.max()), axis, 72).ravel()
            for width, mask in event_masks(nodes).items():
                record(width, "law" if cells == 480 else "coarse_law", mass[mask].sum())
    else:
        path = light_dir(method)
        if not (path / f"light_seed{seed}.pt").exists():
            raise FileNotFoundError(f"Missing fit for {method}, seed {seed}")
        model, _ = fit(
            SWISS,
            seed,
            path,
            None,
            components=20,
            target_tau=4 if method == MATCHED else 1,
        )
        torch.manual_seed(71_000_000 + seed)
        record_samples(model(x.double()).float(), "inference", True)
        # Independent direct draws average over the prescribed Gaussian source.
        src, _ = samplers(SWISS, NOISE, 72_000_000 + seed, "cpu")
        torch.manual_seed(73_000_000 + seed)
        draws = model(src.sample(131072).double()).float()
        record_samples(draws, "law")
    data = pd.DataFrame(rows)
    temp = file.with_suffix(".tmp")
    data.to_csv(temp, index=False)
    temp.replace(file)
    primary = data[(data.width == WIDTH) & (data.estimator == "inference")].iloc[0]
    print(
        seed,
        method,
        "endpoint probability",
        primary.probability,
        "target",
        primary.target_probability,
        flush=True,
    )


def paired_tests(errors):
    from scipy.stats import binomtest

    pairs = []
    for baseline in (BAL, LIGHT, MATCHED):
        diff = errors[SU] - errors[baseline]
        signs = np.sign(diff.where(diff.abs() > 1e-12, 0))
        n = (signs != 0).sum()
        wins = int((signs < 0).sum())
        p = binomtest(wins, int(n), 0.5, alternative="greater").pvalue if n else 1.0
        pairs.append(
            dict(
                baseline=baseline,
                n=len(diff),
                wins=wins,
                ties=int((signs == 0).sum()),
                mean_difference_pp=diff.mean(),
                median_difference_pp=diff.median(),
                min_difference_pp=diff.min(),
                max_difference_pp=diff.max(),
                one_sided_p=p,
            )
        )
    frame = pd.DataFrame(pairs)
    # Holm correction only for the two named primary comparisons.
    ids = frame.iloc[:2].one_sided_p.sort_values().index
    previous = 0.0
    for i, idx in enumerate(ids):
        previous = max(previous, min(1.0, (2 - i) * frame.at[idx, "one_sided_p"]))
        frame.loc[idx, "holm_p"] = previous
    return frame


def summarize():
    inputs = [
        OUT / f"{method}_{seed}.csv"
        for seed in (*SEEDS, *CONFIRM)
        for method in (METHODS if seed in CONFIRM else METHODS[:3])
    ]
    data = pd.concat([pd.read_csv(p) for p in inputs], ignore_index=True)
    for (seed, method), group in data.groupby(["training_seed", "method"]):
        estimators = ["inference", "law"]
        if method in (SU, BAL):
            estimators.append("coarse_law")
        expected = {(width, estimator) for width in CUTS for estimator in estimators}
        actual = set(zip(group.width, group.estimator))
        if actual != expected or len(group) != len(expected):
            raise ValueError(
                f"Incomplete or duplicated scores for {method} seed {seed}"
            )
    if data.groupby(["training_seed", "width"]).target_count.nunique().max() != 1:
        raise ValueError("Methods must use identical held-out target counts")
    np.testing.assert_array_equal(data.target_n, NT)
    np.testing.assert_array_equal(data.query('estimator=="inference"').n, N)
    np.testing.assert_allclose(
        data.absolute_error_pp,
        100 * (data.probability - data.target_probability).abs(),
        atol=1e-10,
    )
    data.to_csv(OUT.parent / "gap_comparison_runs.csv", index=False)
    main = data.query('cohort=="confirm" and width==@WIDTH and estimator=="inference"')
    errors = main.pivot(
        index="training_seed", columns="method", values="absolute_error_pp"
    )
    assert set(errors.index) == set(CONFIRM) and errors.notna().all().all()
    frame = paired_tests(errors)
    frame.to_csv(OUT.parent / "gap_comparison_pairs.csv", index=False)
    print(frame.to_string(index=False), flush=True)


def fit_checks():
    from experiments.gaussian_to_swiss_roll.transport_optimality import Certificate

    torch.set_num_threads(1)
    rows = []
    for method in METHODS:
        tau = 4 if method in (SU, MATCHED) else 1
        if method in (SU, BAL):
            cert = Certificate(SWISS, 1.0, tau, NOISE, 48, method == BAL)
        for seed in CONFIRM:
            if method in (SU, BAL):
                net, rec = load(SWISS, config(method, seed))
                with torch.no_grad():
                    gap = cert.measure(net)["dual_gap"]
                row = dict(
                    steps=rec["steps"],
                    batch=rec["batch"],
                    stable=rec["stable"],
                    native_gap=gap,
                    fit_seconds=rec["solver_s"],
                )
            else:
                state = torch.load(
                    light_dir(method) / f"light_seed{seed}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                row = dict(
                    steps=state["history"][-1]["step"],
                    batch=128,
                    native_gap=state["history"][-1]["reference_excess"],
                    fit_seconds=state["fit_s"],
                )
            rows.append(dict(method=method, seed=seed, **row))
    pd.DataFrame(rows).to_csv(OUT.parent / "gap_comparison_fit.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "evaluate", "summarize"])
    parser.add_argument("method", choices=METHODS, nargs="?")
    parser.add_argument("seeds", type=int, nargs="*")
    args = parser.parse_args()
    if args.stage == "summarize":
        summarize()
        fit_checks()
    elif not args.method or not args.seeds:
        parser.error("Training and evaluation require a method and seed(s).")
    else:
        for seed in args.seeds:
            (train if args.stage == "train" else evaluate)(seed, args.method)
