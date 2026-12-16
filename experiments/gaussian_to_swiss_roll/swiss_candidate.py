"""Fresh paired evaluation of the tau=4 Swiss-roll candidate and fixed baselines."""

import pandas as pd
import torch
import numpy as np
from scipy.spatial.distance import cdist, pdist

from experiments.gaussian_to_swiss_roll.synthetic_suite import BAL, SU, SWISS, SEEDS, Run, artifact_dir
from experiments.gaussian_to_swiss_roll.transport_validation import chain, load, split
from experiments.gaussian_to_swiss_roll.light_benchmark import LIGHT, fit, native_reference
from experiments.gaussian_to_swiss_roll.swiss_study import paired_metrics, quadrature_draws


def evaluate(only_capacity=False):
    folder = artifact_dir(SWISS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    rows = []
    for seed in SEEDS:
        x, target = split(SWISS, seed, 53_000_000, 2048)
        target_within = pdist(target.numpy()).mean()

        def record(method, sampler, endpoints, conditional):
            scores = paired_metrics(x, target, endpoints, conditional)
            points = np.asarray(endpoints)
            raw = (
                2 * cdist(points, target.numpy()).mean()
                - pdist(points).mean()
                - target_within
            )
            np.testing.assert_allclose(
                np.sqrt(max(raw, 0.0)), scores["energy"], atol=1e-7
            )
            rows.append(
                dict(
                    energy_squared_unclipped=raw,
                    method=method,
                    sampler=sampler,
                    training_seed=seed,
                    n=len(x),
                    **scores,
                )
            )
            print(seed, method, sampler, scores, flush=True)

        for method, tau in () if only_capacity else ((SU, 4), (BAL, 1)):
            run = Run(method=method, seed=seed, tau=tau)
            net, _ = load(SWISS, run)
            endpoints, conditional = quadrature_draws(
                net, run, x, seed=41_000_000 + seed
            )
            record(method, "quadrature", endpoints, conditional)
            net.to(device)
            anchors = x[:128].repeat_interleave(32, 0)
            chains = chain(
                net,
                run,
                torch.cat([x, anchors]).to(device),
                1,
                0.0025,
                3200,
                55_000_000 + seed,
            ).cpu()[:, 0]
            record(
                method, "ULA", chains[: len(x)], chains[len(x) :].reshape(128, 32, 2)
            )

        checkpoint_dir = folder / "models/light"
        variants = (
            ((20, 20000),) if only_capacity else ((10, 20000), (10, 40000), (20, 20000))
        )
        for components, budget in variants:
            path = (
                checkpoint_dir if components == 10 else checkpoint_dir / "components20"
            )
            ref = (
                None
                if (path / f"light_seed{seed}.pt").is_file()
                else native_reference(SWISS)
            )
            model, _ = fit(SWISS, seed, path, ref, components=components)
            if budget == 40000:
                state = torch.load(
                    checkpoint_dir / f"continued_seed{seed}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                model.load_state_dict(state["model"])
            torch.manual_seed(55_000_000 + seed)
            endpoints = model(x.double()).float()
            torch.manual_seed(56_000_000 + seed)
            conditional = (
                model(x[:128].repeat_interleave(32, 0).double())
                .float()
                .view(128, 32, 2)
            )
            label = (
                f"direct-{budget}" if components == 10 else f"direct-{budget}-20comp"
            )
            record(LIGHT, label, endpoints, conditional)
    destination = folder / "results/study/fresh_candidate.csv"
    frame = pd.DataFrame(rows)
    if only_capacity:
        previous = pd.read_csv(destination)
        frame = pd.concat(
            [previous[previous.sampler != "direct-20000-20comp"], frame],
            ignore_index=True,
        )
    assert (
        len(frame) == 21
        and not frame.duplicated(["method", "sampler", "training_seed"]).any()
    )
    frame.to_csv(destination, index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only-capacity", action="store_true")
    evaluate(parser.parse_args().only_capacity)
