"""Exploratory checks of the Swiss-roll gap under each formulation's own plan."""

import argparse
import numpy as np
import pandas as pd
import torch

from experiments.gaussian_to_swiss_roll.light_benchmark import fit, native_reference, terms, validation_loss
from experiments.gaussian_to_swiss_roll.swiss_gap_comparison import BAL, CONFIRM, LIGHT, MATCHED, OUT, SU, WIDTH, light_dir
from experiments.gaussian_to_swiss_roll.swiss_region_mass import FIRST, LAST, centerline, interturn_geometry
from experiments.gaussian_to_swiss_roll.synthetic_suite import NOISE, SWISS, samplers


def reference(n, extent=6.0):
    """Unit-entropy discrete optima with the shared quadratic cost and Lebesgue entropy."""
    dx = 2 * extent / n
    axis = -extent + (np.arange(n) + 0.5) * dx
    nodes = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    between, distance = interturn_geometry(nodes)
    event = (between & (distance >= WIDTH)).reshape(n, n)
    gaussian = np.exp(-0.5 * axis**2)
    a = np.outer(gaussian, gaussian)
    a /= a.sum()
    angles = FIRST + (np.arange(2048) + 0.5) * (LAST - FIRST) / 2048
    spiral = centerline(angles)
    factors = [
        np.exp(-0.5 * ((axis[:, None] - c) / (NOISE / 7.5)) ** 2) for c in spiral.T
    ]
    b = factors[0] @ factors[1].T
    b /= b.sum()
    kernel = dx**2 * np.exp(-0.5 * (axis[:, None] - axis) ** 2)
    target = b[event].sum()
    rows = [
        dict(method=BAL, cells=n, target=target, native=target, common=target, mass=1.0)
    ]
    for method, source_power, tau in ((SU, 1, 4), (LIGHT, 0.5, 1), (MATCHED, 0.5, 4)):
        v = np.ones_like(b)
        for _ in range(500):
            u = (a / (kernel @ v @ kernel.T)) ** source_power
            kv = kernel @ u @ kernel.T
            v = (b / kv) ** (tau / (1 + tau))
            ku = kernel @ v @ kernel.T
            mx = u * ku
            residual = mx - a if method == SU else u * mx - a
            if np.abs(residual).sum() < 1e-11:
                break
        else:
            raise ArithmeticError(f"Unconverged scaling for {method} at {n} cells")
        my = v * kv
        np.testing.assert_allclose((v ** (1 / tau) * my), b, atol=1e-12)
        np.testing.assert_allclose(mx.sum(), my.sum(), atol=1e-10)
        common = v * (kernel.T @ (a / ku) @ kernel)
        np.testing.assert_allclose(common.sum(), 1, atol=1e-10)
        rows.append(
            dict(
                method=method,
                cells=n,
                target=target,
                native=my[event].sum() / my.sum(),
                common=common[event].sum(),
                mass=my.sum(),
            )
        )
    return rows


@torch.no_grad()
def learned():
    rows = []
    torch.set_num_threads(1)
    for method in (LIGHT, MATCHED):
        for seed in CONFIRM:
            path = light_dir(method)
            if not (path / f"light_seed{seed}.pt").is_file():
                raise FileNotFoundError(f"Missing fit for {method} seed {seed}")
            model, state = fit(
                SWISS,
                seed,
                path,
                None,
                components=20,
                target_tau=4 if method == MATCHED else 1,
            )
            torch.manual_seed(74_000_000 + seed)
            source = torch.distributions.MixtureSameFamily(
                torch.distributions.Categorical(logits=model.get_log_beta()),
                torch.distributions.Independent(
                    torch.distributions.Normal(
                        model.get_mu(), (model.epsilon * model.get_Sigma()).sqrt()
                    ),
                    1,
                ),
            )
            endpoints = model(source.sample((131072,)))
            between, distance = interturn_geometry(endpoints.numpy())
            event = between & (distance >= WIDTH)
            mass = np.exp(state["log_mass"])
            rows.append(
                dict(
                    method=method,
                    training_seed=seed,
                    n=len(event),
                    count=event.sum(),
                    native=event.mean(),
                    mass=mass,
                )
            )
    return rows


def budget(seed, method):
    """Continue a 20-component fit on fresh training streams with restarted Adam."""
    torch.set_num_threads(1)
    directory = light_dir(method)
    tau = 4 if method == MATCHED else 1
    assert (directory / f"light_seed{seed}.pt").is_file()
    model, state = fit(SWISS, seed, directory, None, components=20, target_tau=tau)
    output = directory / f"continued_seed{seed}.pt"
    if output.exists():
        return torch.load(output, map_location="cpu", weights_only=True)["checks"]
    log_mass = torch.tensor(state["log_mass"], dtype=torch.float64, requires_grad=True)
    ref = native_reference(SWISS, target_tau=tau)
    src, tgt = samplers(SWISS, NOISE, 75_000_000 + seed, "cpu")
    tests, target = samplers(SWISS, NOISE, 70_000_000 + seed, "cpu")
    x = tests.sample(8192)
    mask, d = interturn_geometry(target.sample(200000))
    target_rate = (mask & (d >= WIDTH)).mean()
    adam = torch.optim.Adam([*model.parameters(), log_mass], lr=1e-3)
    checks = []
    for step in range(20001):
        if step % 5000 == 0:
            with torch.no_grad():
                _, gap = validation_loss(model, log_mass, ref, target_tau=tau)
                torch.manual_seed(71_000_000 + seed)
                between, distance = interturn_geometry(model(x.double()))
                p = (between & (distance >= WIDTH)).mean()
                checks.append(
                    dict(
                        training_seed=seed,
                        step=20000 + step,
                        native_gap=float(gap),
                        target_probability=float(target_rate),
                        probability=float(p),
                        absolute_error_pp=float(100 * abs(p - target_rate)),
                    )
                )
        if step == 20000:
            break
        phi, psi = terms(
            model, log_mass, src.sample(128).double(), tgt.sample(128).double()
        )
        loss = (
            log_mass.exp()
            + torch.expm1(-phi).mean()
            + tau * torch.expm1(-psi / tau).mean()
        )
        if not torch.isfinite(loss):
            raise ArithmeticError(
                f"Nonfinite continuation loss for seed {seed} step {step}"
            )
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
    tmp = output.with_suffix(".tmp")
    torch.save(
        dict(model=model.state_dict(), log_mass=log_mass.item(), checks=checks), tmp
    )
    tmp.replace(output)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("reference", "learned", "budget"))
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--method", choices=(LIGHT, MATCHED))
    args = parser.parse_args()
    if args.stage == "budget":
        methods = (args.method,) if args.method else (LIGHT, MATCHED)
        rows = [
            dict(method=m, **r)
            for m in methods
            for seed in args.seeds or CONFIRM
            for r in budget(seed, m)
        ]
        if args.seeds or args.method:
            raise SystemExit(0)
    elif args.stage == "reference":
        rows = [r for n in (240, 480, 720) for r in reference(n)]
    else:
        rows = learned()
    pd.DataFrame(rows).to_csv(
        OUT.parent / f"gap_formulations_{args.stage}.csv", index=False
    )
