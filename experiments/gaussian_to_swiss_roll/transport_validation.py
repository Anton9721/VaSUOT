"""Post-fit assessments for target contamination and Gaussian-to-Swiss-roll."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.special import softmax

from experiments.gaussian_to_swiss_roll.synthetic_suite import (
    BAL,
    NOISE,
    OUT,
    SEEDS,
    SU,
    SWISS,
    Run,
    artifact_dir,
    potential_model,
    samplers,
    weight_dir,
)
from experiments.gaussian_to_swiss_roll.synthetic_evaluation import quantities
from experiments.gaussian_to_swiss_roll.synthetic_reference import GridPlan
from vasuot.inference import ULASampler
from experiments.gaussian_to_swiss_roll.training import Phase

METHODS = (SU, BAL)
ETAS = (0.0025, 0.005, 0.0125, 0.025, 0.05)
LENGTHS = (10, 40, 160, 640, 1600, 3200)
DEFAULT = (0.025, 160)
DIRECTIONS = np.column_stack((np.cos(np.arange(8) * np.pi / 8), np.sin(np.arange(8) * np.pi / 8)))
LEVELS = np.arange(1, 16) / 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def dest(task):
    p = artifact_dir(task) / "results" / "postfit"
    p.mkdir(parents=True, exist_ok=True)
    return p


def split(task, seed, offset, n):
    src, tgt = samplers(task, NOISE, offset + seed, "cpu")
    return src.sample(n), tgt.sample(n)


def load(task, r, noise=NOISE, stage="potential"):
    c = torch.load(weight_dir(task, noise) / (r.key + ".pt"), weights_only=True, map_location="cpu")
    net = potential_model(r).eval().requires_grad_(False)
    net.load_state_dict(c[stage])
    return net, c["record"]


def grid(n, extent):
    axis = -extent + (np.arange(n) + 0.5) * 2 * extent / n
    return np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)


def task_event(task, points):
    if task == OUT:
        return points[..., 0] > 1.5
    from scipy.spatial import cKDTree

    t = np.linspace(1.5 * np.pi, 4.5 * np.pi, 4096)
    curve = np.column_stack((t * np.cos(t), t * np.sin(t))) / 7.5
    return cKDTree(curve).query(points)[0] < 0.16


class ConditionalCheck:
    """Projected CDFs and a task-specific event under each model's own Gibbs density."""

    def __init__(self, task, r, net, x, resolution=120):
        nodes = grid(resolution, 6.0)
        value = net(torch.from_numpy(nodes).float()).flatten().double().numpy()
        energy = -value if r.method == BAL else r.tau * value
        self.p = softmax(-(cdist(x, nodes, "sqeuclidean") * 0.5 + energy) / r.eps, axis=1)
        self.nodes = nodes
        self.mean = self.p @ nodes
        self.event = self.p @ task_event(task, nodes).astype(float)
        self.task = task
        self.thresholds, self.cdfs = [], []
        # Use the actual CDF at each grid quantile, including tied projected nodes.
        for projection in (nodes @ DIRECTIONS.T).T:
            projection = projection.round(9)
            order = projection.argsort()
            ordered = projection[order]
            cdf = self.p[:, order].cumsum(axis=1)
            index = np.array([np.searchsorted(row, LEVELS) for row in cdf])
            cuts = ordered[index]
            end = ordered.searchsorted(cuts, side="right") - 1
            next_value = ordered[np.minimum(end + 1, len(ordered) - 1)]
            self.thresholds.append((cuts + next_value) / 2)
            self.cdfs.append(np.take_along_axis(cdf, end, axis=1))

    def measure(self, samples):
        draws = np.asarray(samples)
        projection_errors = []
        for j, direction in enumerate(DIRECTIONS):
            proj = (draws @ direction).round(9)
            empirical = (proj[:, :, None] <= self.thresholds[j][:, None, :]).mean(axis=1)
            projection_errors.append(((empirical - self.cdfs[j]) ** 2).mean())
        event_delta = task_event(self.task, draws).mean(axis=1) - self.event
        cdf = np.mean(projection_errors)
        event_mse = np.mean(event_delta**2)
        return dict(
            score=0.8 * cdf + 0.2 * event_mse,
            cdf_mse=cdf,
            event_mse=event_mse,
            event_bias=event_delta.mean(),
            mean_mse=np.square(draws.mean(1) - self.mean).sum(1).mean(),
        )

    def iid(self, repeats, seed):
        rng = np.random.default_rng(seed)
        return np.stack([self.nodes[rng.choice(len(row), repeats, p=row)] for row in self.p])


def chain(net, r, x, repeats, eta, steps, seed, observe=None):
    sampler = ULASampler(
        eps=r.eps, tau=r.tau if r.method != BAL else 1.0, step_size=eta, num_steps=steps
    )

    def energy(y):
        return -net(y) if r.method == BAL else net(y)

    return sampler.sample_conditional(
        x,
        energy,
        num_samples=repeats,
        generator=torch.Generator(device=x.device).manual_seed(seed),
        on_step=observe,
    )


def tune(task):
    folder = dest(task)
    rows = []
    for method in METHODS:
        for seed in SEEDS:
            r = Run(method=method, seed=seed)
            net, _ = load(task, r)
            x, _ = split(task, seed, 10_000_000, 48)
            check = ConditionalCheck(task, r, net, x)
            net.to(DEVICE)
            for eta in ETAS:

                def observe(step, current):
                    if step in LENGTHS:
                        rows.append(
                            dict(
                                method=method,
                                seed=seed,
                                eta=eta,
                                steps=step,
                                **check.measure(current.cpu().numpy()),
                            )
                        )

                chain(net, r, x.to(DEVICE), 24, eta, max(LENGTHS), 11_000_000 + seed, observe)
            print("validated", task, method, seed, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(folder / "ula_validation.csv", index=False)


def refine(task):
    p = dest(task)
    df = pd.read_csv(p / "ula_validation.csv")
    base = df[df.eta.isin(ETAS) & df.steps.isin(LENGTHS)].copy()
    ranking = base.groupby(["method", "eta", "steps"], as_index=False).score.mean()
    winners = (
        ranking.sort_values(["score", "steps", "eta"]).drop_duplicates("method").set_index("method")
    )
    rows = []
    progress = p / ".refinement"
    progress.mkdir(exist_ok=True)
    for method, winner in winners.iterrows():
        eta, steps = winner.eta, int(winner.steps)
        if steps != max(LENGTHS) and eta != min(ETAS):
            continue
        additions = {(eta, 2 * steps), (eta / 2, 2 * steps), (eta / 2, 4 * steps)}
        for seed in SEEDS:
            r = Run(method=method, seed=seed)
            model_path = weight_dir(task, NOISE) / (r.key + ".pt")
            digest = hashlib.sha256(
                Path(__file__).read_bytes() + model_path.read_bytes()
            ).hexdigest()[:12]
            cache = progress / f"{method}-{seed}-{eta}-{steps}-{digest}.csv"
            if cache.exists():
                rows.extend(pd.read_csv(cache).to_dict("records"))
                continue
            start = len(rows)
            r = Run(method=method, seed=seed)
            net, _ = load(task, r)
            x, _ = split(task, seed, 10_000_000, 48)
            check = ConditionalCheck(task, r, net, x)
            net.to(DEVICE)
            for h in sorted({h for h, _ in additions}):
                lengths = {
                    n for a, n in additions if a == h and (h not in ETAS or n not in LENGTHS)
                }
                if not lengths:
                    continue

                def observe(step, current):
                    if step in lengths:
                        rows.append(
                            dict(
                                method=method,
                                seed=seed,
                                eta=h,
                                steps=step,
                                **check.measure(current.cpu().numpy()),
                            )
                        )

                chain(net, r, x.to(DEVICE), 24, h, max(lengths), 11_000_000 + seed, observe)
            temp = cache.with_suffix(".tmp")
            pd.DataFrame(rows[start:]).to_csv(temp, index=False)
            temp.replace(cache)
            print("refined", task, method, seed, flush=True)
    full = pd.concat(
        [base.assign(stage="initial"), pd.DataFrame(rows).assign(stage="refinement")],
        ignore_index=True,
    )
    assert not full.duplicated(["method", "seed", "eta", "steps"]).any()
    full.to_csv(p / "ula_validation.csv", index=False)
    mean = full.groupby(["method", "eta", "steps"], as_index=False).score.mean()
    mean.sort_values(["score", "steps", "eta"]).drop_duplicates("method").to_csv(
        p / "ula_choice.csv", index=False
    )


def test(task):
    p = dest(task)
    # Choices come exclusively from the validation pass above.
    validation = pd.read_csv(p / "ula_validation.csv")
    if "stage" not in validation.columns:
        raise ValueError("Complete the post-fit calibration before testing")
    choice = pd.read_csv(p / "ula_choice.csv").set_index("method")
    expected = validation.groupby(["method", "eta", "steps"], as_index=False).score.mean()
    expected = (
        expected.sort_values(["score", "steps", "eta"])
        .drop_duplicates("method")
        .set_index("method")
    )
    pd.testing.assert_frame_equal(choice.sort_index(), expected.sort_index(), check_exact=False)
    all_metrics, all_scores = [], []
    progress = p / ".test-progress"
    progress.mkdir(exist_ok=True)
    refs = {}
    refs[False] = GridPlan(task, 1, 1, NOISE, 72, False)
    for seed in SEEDS:
        # A seed is published only after both methods of measuring ULA and all
        # model/reference comparisons have finished. Final tables span all seeds.
        digest = hashlib.sha256((p / "ula_choice.csv").read_bytes())
        digest.update(Path(__file__).read_bytes())
        for method in METHODS:
            model_path = weight_dir(task, NOISE) / (Run(method=method, seed=seed).key + ".pt")
            digest.update(model_path.read_bytes())
        signature = digest.hexdigest()[:12]
        metric_file = progress / f"{signature}-{seed}-metrics.csv"
        score_file = progress / f"{signature}-{seed}-scores.csv"
        if metric_file.exists() and score_file.exists():
            all_metrics.append(pd.read_csv(metric_file))
            all_scores.append(pd.read_csv(score_file))
            continue
        perf, scores, paths, samples = [], [], {}, {}
        x, y = split(task, seed, 12_000_000, 1024)
        for method in METHODS:
            r = Run(method=method, seed=seed)
            net, _ = load(task, r)
            check = ConditionalCheck(task, r, net, x[:128])
            fine = ConditionalCheck(task, r, net, x[:128], resolution=180)
            scores.append(
                dict(
                    method=method,
                    seed=seed,
                    setting="iid",
                    **check.measure(check.iid(32, 15_000_000 + seed)),
                )
            )
            pair = (float(choice.loc[method, "eta"]), int(choice.loc[method, "steps"]))
            for setting, (eta, steps) in [("default", DEFAULT), ("selected", pair)]:
                # Match CPU timing to grid inference. Capture plotted states in a separate replay.
                net.cpu()
                with Phase(cuda=False) as phase:
                    draw = chain(net, r, x, 1, eta, steps, 13_000_000 + seed)[:, 0]
                cond = chain(
                    net.to(DEVICE), r, x[:128].to(DEVICE), 32, eta, steps, 14_000_000 + seed
                ).cpu()
                perf.append(
                    dict(
                        method=method,
                        seed=seed,
                        setting=setting,
                        eta=eta,
                        steps=steps,
                        infer_s=phase.seconds,
                        infer_rss_mib=phase.rss_mb,
                        **quantities(task, x, y, draw, cond, refs[False]),
                    )
                )
                scores.append(
                    dict(
                        method=method,
                        seed=seed,
                        setting=setting,
                        eta=eta,
                        steps=steps,
                        fine_score=fine.measure(cond)["score"],
                        **check.measure(cond),
                    )
                )
                if seed == 42 and setting == "selected":
                    samples[method] = draw.numpy()
                    # Reuse the full CPU batch and random stream from the timed call.
                    states = []
                    frames = {}
                    # Select the same source ID for every solver. SU runs first;
                    # indexing by its test endpoint is only for the outlier illustration.
                    hits = np.flatnonzero(samples[SU][:, 0] > 1.5)
                    index = int(hits[0]) if task == OUT and len(hits) else 0
                    dense_track = np.empty((steps + 1, 2), dtype=np.float32)

                    def capture(step, current):
                        dense_track[step] = current[index, 0].numpy()
                        if step in (0, steps // 4, steps // 2, steps):
                            frames[step] = current[:, 0].numpy().copy()
                        if step in (0, steps) or step % max(1, steps // 160) == 0:
                            states.append((step, current[:, 0].numpy().copy()))

                    last = chain(net.cpu(), r, x, 1, eta, steps, 13_000_000 + seed, capture)[:, 0]
                    torch.testing.assert_close(last, draw, rtol=0, atol=0)
                    paths[method + "_illustrated"] = dense_track
                    paths[method + "_index"] = np.asarray(index)
                    paths[method] = np.stack([v for _, v in states])
                    paths[method + "_steps"] = np.array([s for s, _ in states])
                    paths[method + "_frames"] = np.stack(list(frames.values()))
                    paths[method + "_frame_steps"] = np.array(list(frames))
            print("tested", task, method, seed, flush=True)
        if seed == 42:
            samples.update(source=x.numpy(), target=y.numpy())
            np.savez_compressed(p / "paths.npz", **paths)
            np.savez_compressed(p / "samples.npz", **samples)
        for records, file, combined in [
            (perf, metric_file, all_metrics),
            (scores, score_file, all_scores),
        ]:
            data = pd.DataFrame(records)
            temp = file.with_suffix(".tmp")
            data.to_csv(temp, index=False)
            temp.replace(file)
            combined.append(data)
    pd.concat(all_metrics, ignore_index=True).to_csv(p / "test_metrics.csv", index=False)
    pd.concat(all_scores, ignore_index=True).to_csv(p / "test_sampler.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "refine", "test"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    for task in (SWISS,):
        if args.stage == "tune":
            tune(task)
            refine(task)
        elif args.stage == "refine":
            refine(task)
        else:
            test(task)
