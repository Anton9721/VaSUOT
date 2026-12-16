"""Swiss-roll protocol ablations with paired endpoint and conditional metrics."""

from dataclasses import replace
from experiments.gaussian_to_swiss_roll.synthetic_suite import BAL, SU, Run, SWISS, NOISE, train_long

SWEEPS = {
    "eps": (0.5, 1.0, 1.5),
    "tau": (0.25, 1.0, 4.0),
    "k": (32, 64, 128, 256),
    "g_width": (64, 128, 256),
    "xi_width": (64, 128, 256),
}


def train_balanced():
    for field in ("eps", "k", "g_width", "xi_width"):
        for v in SWEEPS[field]:
            run = replace(Run(method=BAL), **{field: v})
            train_long(SWISS, run, NOISE)


def light_variant(eps, tau, components=10):
    from experiments.gaussian_to_swiss_roll.light_benchmark import fit, native_reference
    from experiments.gaussian_to_swiss_roll.synthetic_suite import weight_dir
    import torch

    torch.set_num_threads(1)
    directory = weight_dir(SWISS, NOISE) / "light"
    if (eps, tau, components) != (1.0, 1.0, 10):
        directory = directory / (
            f"e{eps:g}_t{tau:g}" if components == 10 else f"components{components}"
        )
        directory.mkdir(exist_ok=True)
    ref = native_reference(SWISS, eps=eps, target_tau=tau)
    return fit(SWISS, 42, directory, ref, eps, tau, components)


def output():
    from experiments.gaussian_to_swiss_roll.synthetic_suite import artifact_dir

    return artifact_dir(SWISS) / "results/study"


def paired_metrics(x, y, endpoints, conditional):
    from vasuot.metrics import energy_distance, conditional_variance, transport_cost

    return dict(
        energy=energy_distance(endpoints, y),
        vcond=conditional_variance(conditional),
        cost=transport_cost(x, endpoints),
    )


def quadrature_draws(net, run, x, seed=42):
    """Sample a midpoint approximation to each learned conditional, bypassing ULA."""
    import numpy as np
    import torch
    from scipy.special import softmax
    from scipy.spatial.distance import cdist
    from experiments.gaussian_to_swiss_roll.transport_validation import grid

    nodes = grid(120, 6.0)
    with torch.no_grad():
        energy = net(torch.from_numpy(nodes).float()).flatten().double().numpy()
    energy *= -1 if run.method == BAL else run.tau

    def draw(n, reps, seed):
        rng = np.random.default_rng(seed)
        points = []
        for start in range(0, n, 32):
            block = x[start : min(start + 32, n)]
            prob = softmax(
                -(cdist(block, nodes, "sqeuclidean") * 0.5 + energy) / run.eps, axis=1
            )
            cdf = prob.cumsum(1)
            cdf[:, -1] = 1.0
            u = rng.random((len(block), reps))
            points.extend(nodes[row.searchsorted(z)] for row, z in zip(cdf, u))
        return np.stack(points)

    return draw(len(x), 1, 13_000_000 + seed)[:, 0], draw(128, 32, 14_000_000 + seed)


def assess_sweeps(methods=None):
    import pandas as pd
    import torch
    from experiments.gaussian_to_swiss_roll.light_benchmark import LIGHT
    from experiments.gaussian_to_swiss_roll.transport_optimality import Certificate
    from experiments.gaussian_to_swiss_roll.transport_validation import load, split

    torch.set_num_threads(1)
    x, y = split(SWISS, 42, 12_000_000, 1024)
    rows = []
    for method in methods or (SU, BAL, LIGHT):
        cache = {}
        certificates = {}
        for field, values in SWEEPS.items():
            if field == "tau" and method == BAL:
                continue
            if field in ("k", "g_width", "xi_width") and method not in (SU, BAL):
                continue
            for value in values:
                run = replace(Run(method=method), **{field: value})
                if run not in cache:
                    diagnostics = {}
                    if method in (SU, BAL):
                        model, rec = load(SWISS, run)
                        endpoints, conditional = quadrature_draws(model, run, x)
                        cert_key = (run.eps, run.tau)
                        if cert_key not in certificates:
                            certificates[cert_key] = Certificate(
                                SWISS, run.eps, run.tau, NOISE, 48, method == BAL
                            )
                        with torch.no_grad():
                            gap = certificates[cert_key].measure(model)["dual_gap"]
                        h = pd.DataFrame(rec["history"])
                        diagnostics = dict(
                            fit_s=rec["solver_s"],
                            steps=rec["steps"],
                            stable=rec["stable"],
                            gap=gap,
                            loss_sd=h[h.step >= 0.8 * rec["steps"]].loss.std(),
                        )
                    else:
                        model, state = light_variant(run.eps, run.tau)
                        torch.manual_seed(13_000_042)
                        endpoints = model(x.double()).float()
                        torch.manual_seed(14_000_042)
                        conditional = (
                            model(x[:128].repeat_interleave(32, 0).double())
                            .float()
                            .view(128, 32, 2)
                        )
                        diagnostics = dict(
                            fit_s=state["fit_s"],
                            steps=20000,
                            native_excess=state["history"][-1]["reference_excess"],
                        )
                    cache[run] = {
                        **paired_metrics(x, y, endpoints, conditional),
                        **diagnostics,
                    }
                rows.append(
                    dict(
                        method=method,
                        parameter=field,
                        value=value,
                        seed=42,
                        **cache[run],
                    )
                )
    if methods is None or LIGHT in methods:
        for level in (5, 10, 20):
            model, state = light_variant(1.0, 1.0, level)
            torch.manual_seed(13_000_042)
            endpoints = model(x.double()).float()
            torch.manual_seed(14_000_042)
            cond = (
                model(x[:128].repeat_interleave(32, 0).double())
                .float()
                .view(128, 32, 2)
            )
            rows.append(
                dict(
                    method=LIGHT,
                    parameter="components",
                    value=level,
                    seed=42,
                    **paired_metrics(x, y, endpoints, cond),
                    fit_s=state["fit_s"],
                    steps=20000,
                    native_excess=state["history"][-1]["reference_excess"],
                )
            )
    frame = pd.DataFrame(rows)
    if methods is None:
        frame.to_csv(output() / "protocol_ablation.csv", index=False)
    return frame


def replicated_penalty():
    """Evaluate every archived penalty fit on its own independent test stream."""
    import torch
    import pandas as pd
    from experiments.gaussian_to_swiss_roll.synthetic_suite import SEEDS
    from experiments.gaussian_to_swiss_roll.transport_validation import load, split

    torch.set_num_threads(1)
    rows = []
    for seed in SEEDS:
        x, y = split(SWISS, seed, 12_000_000, 1024)
        for tau in SWEEPS["tau"]:
            r = Run(method=SU, seed=seed, tau=tau)
            net, _ = load(SWISS, r)
            endpoints, cond = quadrature_draws(net, r, x, seed)
            rows.append(
                dict(seed=seed, tau=tau, **paired_metrics(x, y, endpoints, cond))
            )
    pd.DataFrame(rows).to_csv(output() / "replicated_penalty.csv", index=False)


def assess_ula():
    """Frozen seed-42 networks; time marginal draws separately from conditional replicates."""
    import pandas as pd
    import torch
    from time import perf_counter
    from experiments.gaussian_to_swiss_roll.transport_validation import chain, load, split

    torch.set_num_threads(4)
    x, y = split(SWISS, 42, 12_000_000, 1024)
    rows = []
    for method in (SU, BAL):
        run = Run(method=method)
        net, _ = load(SWISS, run)
        for eta in (0.0025, 0.0125, 0.025):
            lengths = (40, 160, 640)
            endpoints, conditional, times = {}, {}, {}
            start = perf_counter()

            def record_marginal(s, points):
                if s in lengths:
                    times[s] = perf_counter() - start
                    endpoints[s] = points[:, 0].clone()

            def record_conditional(s, points):
                if s in lengths:
                    conditional[s] = points.clone()

            chain(net, run, x, 1, eta, max(lengths), 13_000_042, record_marginal)
            chain(
                net, run, x[:128], 32, eta, max(lengths), 14_000_042, record_conditional
            )
            for s in lengths:
                rows.append(
                    dict(
                        method=method,
                        eta=eta,
                        steps=s,
                        seed=42,
                        infer_s=times[s],
                        **paired_metrics(x, y, endpoints[s], conditional[s]),
                    )
                )
    pd.DataFrame(rows).to_csv(output() / "protocol_ula.csv", index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "measure", "ula"])
    stage = parser.parse_args().stage
    if stage == "train":
        train_balanced()
        for field in ("eps", "tau"):
            for value in SWEEPS[field]:
                r = replace(Run(), **{field: value})
                light_variant(r.eps, r.tau)
        for components in (5, 20):
            light_variant(1.0, 1.0, components)
    elif stage == "measure":
        assess_sweeps()
        replicated_penalty()
    else:
        assess_ula()
