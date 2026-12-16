"""Protocol evaluation for the outlier and noisy Swiss-roll benchmarks."""

import argparse
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import softmax

from experiments.gaussian_to_swiss_roll.synthetic_suite import (
    IMB,
    OUT,
    SWISS,
    artifact_dir,
    potential_model,
    HIGH,
    NOISE,
    BOUNDARY,
    OUTLIER_X,
    SIGMA,
    SU,
    BAL,
    SEEDS,
    Run,
    jobs,
    weight_dir,
    samplers,
)
from experiments.gaussian_to_swiss_roll.synthetic_reference import GridPlan, GRIDS
N, ANCHORS, DRAWS = 1024, 128, 32
ETA, S = 0.025, 160
REF = "SU-Sinkhorn"
from vasuot.inference import ULASampler
from vasuot.metrics import (
    transport_cost,
    wasserstein2_distance,
    barycentric_projection_error,
    conditional_variance,
    energy_distance,
)
from experiments.gaussian_to_swiss_roll.training import Phase

BAL_REF = "Balanced Sinkhorn"
COMMON = [
    "cost",
    "w2",
    "bme",
    "vcond",
    "solver_s",
    "infer_s",
    "solver_gpu_mib",
    "solver_rss_mib",
    "infer_rss_mib",
]


def heldout(task, seed, noise):
    src, tgt = samplers(task, noise, 4_000_000 + seed, "cpu")
    return src.sample(N), tgt.sample(N)


def spiral_width(samples):
    t = np.linspace(1.5 * np.pi, 4.5 * np.pi, 4096)
    curve = np.column_stack((t * np.cos(t), t * np.sin(t))) / 7.5
    distance, _ = cKDTree(curve).query(np.asarray(samples))
    return np.sqrt(np.mean(distance**2))


def quantities(task, x, y, samples, conditional, ref):
    scores = dict(
        cost=transport_cost(x, samples),
        w2=wasserstein2_distance(samples, y),
        bme=barycentric_projection_error(conditional.mean(1), ref.barycenter(x[:ANCHORS].numpy())),
        vcond=conditional_variance(conditional),
    )
    if task == IMB:
        left = float(np.mean(np.asarray(samples)[:, 0] < 0))
        delta = left - ref.mass_left
        scores.update(
            mass_left=left,
            mass_right=1 - left,
            ref_mass_left=ref.mass_left,
            delta_left=delta,
            delta_right=-delta,
            abs_mass_error=abs(delta),
        )
    elif task == OUT:
        scores["outlier_mass"] = float(np.mean(np.asarray(samples)[:, 0] > BOUNDARY))
        scores["outlier_core"] = np.mean(
            np.linalg.norm(np.asarray(samples) - [OUTLIER_X, 0.35], axis=1) < 2 * SIGMA
        )
        scores["su_ref_mass"] = ref.outlier
        scores["mass_delta"] = scores["outlier_mass"] - ref.outlier
    else:
        scores["energy"] = energy_distance(samples, y)
        scores["spiral_width"] = spiral_width(samples)
        scores["target_width"] = spiral_width(y)
    return scores


def references(task):
    refs, stats, convergence = {}, {}, []
    combinations = {(r.eps, r.tau, noise, False) for r, noise in jobs(task)}
    combinations.add((1.0, 1.0, NOISE, True))
    for eps, tau, noise, balanced in sorted(combinations):
        anchor = heldout(task, 42, noise)[0][:ANCHORS].numpy()
        prev = None
        for n in GRIDS:
            for seed in SEEDS if n == GRIDS[-1] else SEEDS[:1]:
                with Phase(cuda=False) as phase:
                    ref = GridPlan(task, eps, tau, noise, n, balanced)
                stats[eps, tau, noise, balanced, seed] = dict(
                    solver_s=phase.seconds, solver_rss_mib=phase.rss_mb, solver_gpu_mib=0.0
                )
            bary = ref.barycenter(anchor)
            convergence.append(
                dict(
                    eps=eps,
                    tau=tau,
                    noise=noise,
                    balanced=balanced,
                    cells_per_axis=n,
                    exact_cost=ref.cost,
                    row_l1=ref.row_error,
                    outlier_mass=ref.outlier if task == OUT else np.nan,
                    mass_left=ref.mass_left if task == IMB else np.nan,
                    bary_change_rms=np.nan
                    if prev is None
                    else np.sqrt(((bary - prev) ** 2).sum(1).mean()),
                )
            )
            prev = bary
        refs[eps, tau, noise, balanced] = ref
    return refs, stats, convergence


def learned_grid(task, run, potential, x, cond, ref, matched):
    # Integrate independently of target density on the full uniform square.
    def grid_energy(extent, n):
        axis = -extent + (np.arange(n) + 0.5) * 2 * extent / n
        nodes = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
        with torch.no_grad():
            value = (
                potential(torch.as_tensor(nodes, dtype=torch.float32))
                .flatten()
                .numpy()
                .astype(float)
            )
        return nodes, value * (1 if run.method == BAL else run.tau)

    grid, energy = grid_energy(4.5, 96)
    # Integrate over the same 1024 held-out sources used for ordinary ULA.
    # Aggregate in blocks to bound the memory needed for conditional probabilities.
    marginal = np.zeros(len(grid))
    means = []
    for block in np.array_split(x, 16):
        prob = softmax(-(cdist(block, grid, "sqeuclidean") * 0.5 + energy) / run.eps, axis=1)
        marginal += prob.sum(0) / len(x)
        means.append(prob @ grid)
    bary = np.concatenate(means)[:ANCHORS]
    result = dict(
        stationary_bme=barycentric_projection_error(bary, ref.barycenter(x[:ANCHORS])),
        ula_to_stationary_bme=barycentric_projection_error(cond.mean(1), bary),
        matched_stationary_bme=barycentric_projection_error(bary, matched.barycenter(x[:ANCHORS])),
    )
    wide, wide_energy = grid_energy(6.0, 128)
    wide_prob = softmax(
        -(cdist(x[:ANCHORS], wide, "sqeuclidean") * 0.5 + wide_energy) / run.eps, axis=1
    )
    result["outside_original_domain"] = (
        wide_prob[:, np.max(np.abs(wide), axis=1) > 4.5].sum(1).mean()
    )
    result["domain_bary_rms"] = np.sqrt(barycentric_projection_error(wide_prob @ wide, bary))
    if task == OUT:
        result["stationary_outlier"] = marginal[grid[:, 0] > BOUNDARY].sum()
        result["stationary_core"] = marginal[
            np.linalg.norm(grid - [OUTLIER_X, 0.35], axis=1) < 2 * SIGMA
        ].sum()
    elif task == IMB:
        result["stationary_left"] = marginal[grid[:, 0] < 0].sum()
    else:
        t = np.linspace(1.5 * np.pi, 4.5 * np.pi, 4096)
        curve = np.stack((t * np.cos(t), t * np.sin(t)), axis=1) / 7.5
        dist, _ = cKDTree(curve).query(grid)
        result["stationary_width"] = np.sqrt(marginal @ dist**2)
    return result


def evaluate(task):
    torch.set_num_threads(4)
    dest = artifact_dir(task) / "results"
    dest.mkdir(exist_ok=True)
    refs, timings, conv = references(task)
    pd.DataFrame(conv).to_csv(dest / "grid_convergence.csv", index=False)
    rows, ula, transfer, history, stationary = [], [], [], [], []
    validation, epochs, early, recovery = [], [], [], []
    viz = {}
    for r, noise in jobs(task):
        checkpoint = torch.load(
            weight_dir(task, noise) / f"{r.key}.pt", map_location="cpu", weights_only=True
        )
        record = checkpoint["record"]
        assert (
            record["protocol"] == ("extended-mh-v1" if r.method == BAL else "extended-ratio-v2")
            and record["task"] == task
            and record["noise"] == noise
        )
        assert record["config"] == asdict(r) and record["steps"] >= 6000
        prior = record.get("prior_attempt", {})
        validation.extend(dict(key=r.key, noise=noise, **v) for v in record["validation"])
        epochs.append(
            dict(
                key=r.key,
                noise=noise,
                steps=record["steps"],
                stable=record["stable"],
                prior_steps=prior.get("steps", 0),
                target_batch=record.get("target_batch", 64),
                method=r.method,
                seed=r.seed,
            )
        )
        g = potential_model(r)
        g.load_state_dict(checkpoint["potential"])
        g.eval().requires_grad_(False)

        def potential(y):
            return -g(y) if r.method == BAL else g(y)

        x, y = heldout(task, r.seed, noise)
        ref = refs[r.eps, r.tau, noise, False]
        history.extend(dict(key=r.key, noise=noise, **h) for h in record["history"])

        def draw(eta, steps, anchors, n, offset):
            gen = torch.Generator().manual_seed(2_000_000 + r.seed + offset)
            sampler = ULASampler(
                eps=r.eps, tau=1 if r.method == BAL else r.tau, step_size=eta, num_steps=steps
            )
            return sampler.sample_conditional(anchors, potential, num_samples=n, generator=gen)

        sweep = r == Run() and noise == NOISE
        settings = [(ETA, S)]
        if sweep:
            settings += [
                (e, s) for e in (0.01, ETA, 0.05) for s in (40, S, 320) if (e, s) != (ETA, S)
            ]
        for eta, steps in settings:
            with Phase(cuda=False) as phase:
                samples = draw(eta, steps, x, 1, 0)[:, 0]
            cond = draw(eta, steps, x[:ANCHORS], DRAWS, 1)
            scores = quantities(task, x, y, samples, cond, ref)
            main = r == Run(method=r.method, seed=r.seed)
            item = dict(
                **asdict(r),
                key=r.key,
                noise=noise,
                main=main and noise == NOISE,
                eta=eta,
                ula_steps=steps,
                train_steps=record["steps"],
                **scores,
                infer_s=phase.seconds,
                infer_rss_mib=phase.rss_mb,
                infer_gpu_mib=0.0,
                fit_solver_s=record["solver_s"],
                solver_s=record["solver_s"] + prior.get("solver_s", 0),
                solver_gpu_mib=max(record["solver_gpu_mib"], prior.get("solver_gpu_mib", 0)),
                solver_rss_mib=max(record["solver_rss_mib"], prior.get("solver_rss_mib", 0)),
                target_batch=record.get("target_batch", 64),
            )
            if sweep:
                ula.append(item)
            if (eta, steps) != (ETA, S):
                continue
            rows.append(item)
            if main and noise == NOISE:
                stationary.append(
                    dict(
                        method=r.method,
                        seed=r.seed,
                        **learned_grid(
                            task,
                            r,
                            potential,
                            x.numpy(),
                            cond,
                            ref,
                            refs[r.eps, r.tau, noise, r.method == BAL],
                        ),
                    )
                )
            if main and task == SWISS and r.method in (SU, BAL):
                for test_noise in (NOISE, HIGH):
                    _, test_y = heldout(task, r.seed, test_noise)
                    test_ref = refs[r.eps, r.tau, test_noise, False]
                    transfer.append(
                        dict(
                            method=r.method,
                            seed=r.seed,
                            train_noise=noise,
                            test_noise=test_noise,
                            **quantities(task, x, test_y, samples, cond, test_ref),
                        )
                    )
            if r.seed == 42:
                suffix = "" if noise == NOISE else "_high"
                viz[r.key + suffix] = samples.numpy()
                viz[r.key + suffix + "_bary"] = cond.mean(1).numpy()
                viz["target" + suffix] = y.numpy()
                viz["source"] = x.numpy()
        if "early_potential" in checkpoint:
            g.load_state_dict(checkpoint["early_potential"])
            samples = draw(ETA, S, x, 1, 0)[:, 0]
            cond = draw(ETA, S, x[:ANCHORS], DRAWS, 1)
            early.append(
                dict(
                    method=r.method,
                    seed=r.seed,
                    train_steps=2200,
                    **quantities(task, x, y, samples, cond, ref),
                    **learned_grid(
                        task,
                        r,
                        potential,
                        x.numpy(),
                        cond,
                        ref,
                        refs[r.eps, r.tau, noise, r.method == BAL],
                    ),
                )
            )
        diag = (
            artifact_dir(task) / "diagnostics" / ("high_noise" if noise == HIGH else "base_noise")
        )
        if (diag / "capped" / (r.key + ".pt")).exists():
            for stage in ("capped", "large_target_batch"):
                attempt = torch.load(
                    diag / stage / (r.key + ".pt"), map_location="cpu", weights_only=True
                )
                rec = attempt["record"]
                g.load_state_dict(attempt["potential"])
                samp = draw(ETA, S, x, 1, 0)[:, 0]
                cs = draw(ETA, S, x[:ANCHORS], DRAWS, 1)
                recovery.append(
                    dict(
                        key=r.key,
                        noise=noise,
                        stage=stage,
                        steps=rec["steps"],
                        stable=rec["stable"],
                        target_batch=rec.get("target_batch", 64),
                        log_norm=rec["validation"][-1]["log_density_ratio_norm"],
                        solver_s=rec["solver_s"],
                        **quantities(task, x, y, samp, cs, ref),
                    )
                )
        print(task, noise, r.key, flush=True)
    for (eps, tau, noise, balanced), ref in refs.items():
        if task == SWISS or (balanced and task == OUT):
            continue
        for seed in SEEDS:
            x, y = heldout(task, seed, noise)
            with Phase(cuda=False) as phase:
                samples = ref.draw(x.numpy(), 1, 2_000_000 + seed)[:, 0]
            cond = ref.draw(x[:ANCHORS].numpy(), DRAWS, 2_000_001 + seed)
            name = BAL_REF if balanced else REF
            item = dict(
                method=name,
                seed=seed,
                eps=eps,
                tau=tau,
                noise=noise,
                main=eps == tau == 1 and noise == NOISE,
                **quantities(task, x, y, samples, cond, refs[eps, tau, noise, False]),
                **timings[eps, tau, noise, balanced, seed],
                infer_s=phase.seconds,
                infer_rss_mib=phase.rss_mb,
                infer_gpu_mib=0.0,
            )
            rows.append(item)
            if seed == 42 and item["main"]:
                viz[name] = samples
                viz[name + "_bary"] = ref.barycenter(x[:ANCHORS].numpy())
    df = pd.DataFrame(rows)
    fields = (
        COMMON
        + {
            OUT: ["outlier_mass", "su_ref_mass", "mass_delta", "outlier_core"],
            SWISS: ["energy", "spiral_width", "target_width"],
            IMB: ["mass_left", "mass_right", "abs_mass_error", "delta_left", "delta_right"],
        }[task]
    )
    summary = df[df.main].groupby("method")[fields].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(dest / "main_summary.csv")
    df.to_csv(dest / "runs.csv", index=False)
    for file, data in [
        ("ula_sensitivity", ula),
        ("training_history", history),
        ("stationary_check", stationary),
        ("noise_transfer", transfer),
        ("validation", validation),
        ("target_batch_retry", recovery),
        ("epochs", epochs),
        ("early_checkpoint", early),
    ]:
        if data:
            pd.DataFrame(data).to_csv(dest / (file + ".csv"), index=False)
    np.savez_compressed(dest / "plot_samples.npz", **viz)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", choices=(SWISS,))
    evaluate(parser.parse_args().benchmark)
