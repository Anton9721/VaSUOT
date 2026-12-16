"""Fit the authors' diagonal U-LightOT baseline and evaluate its conditional and native plan."""

from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch

from experiments.gaussian_to_swiss_roll.synthetic_suite import NOISE, SWISS, SEEDS, artifact_dir, samplers
from experiments.gaussian_to_swiss_roll.synthetic_reference import GridPlan, densities
from experiments.gaussian_to_swiss_roll.synthetic_evaluation import quantities
from experiments.gaussian_to_swiss_roll.transport_validation import grid, split, task_event
from experiments.gaussian_to_swiss_roll.training import Phase
from experiments.vendor.ulight.ulight_ot import ULightOT

LIGHT = "U-LightOT"
COMMIT = "16be317eef00431dd6c118ab5511940199fd5010"


def native_reference(task, n=96, eps=1.0, target_tau=1.0, *, target_weights=None):
    # Quadratic Gibbs kernel is a tensor product. Each 2-D cell has area dx².
    extent = 6.0
    pts = grid(n, extent)
    ax = np.unique(pts[:, 0])
    dx = 2 * extent / n
    one = np.exp(-0.5 * (ax[:, None] - ax[None, :]) ** 2 / eps) * dx**2
    if target_weights is None:
        a, b = densities(task, pts, NOISE)
    else:
        a = np.exp(-0.5 * (pts**2).sum(axis=1))
        b = target_weights
    a = (a / a.sum()).reshape(n, n)
    b = (b / b.sum()).reshape(n, n)
    v = np.ones_like(b)
    for _ in range(500):
        u = (a / (one @ v @ one.T)) ** (1 / (1 + eps))
        next_v = (b / (one @ u @ one.T)) ** (target_tau / (target_tau + eps))
        if np.max(abs(v - next_v)) < 1e-13:
            v = next_v
            break
        v = next_v
    mx = u * (one @ v @ one.T)
    my = v * (one @ u @ one.T)
    np.testing.assert_allclose(mx.sum(), my.sum(), rtol=1e-11)
    assert (
        np.abs(u**eps * mx - a).sum() < 1e-9
        and np.abs(v ** (eps / target_tau) * my - b).sum() < 1e-9
    )
    return (
        pts,
        a.flatten(),
        b.flatten(),
        float(mx.sum()),
        float(my.flatten() @ task_event(task, pts) / mx.sum()),
    )


def terms(model, log_mass, x, y):
    psi = model.epsilon * model.get_potential(y) + y.square().sum(-1) / 2
    phi = (
        model.epsilon * (model.get_marginal(x) + log_mass - model.get_C(x))
        + x.square().sum(-1) / 2
    )
    return phi, psi


@torch.no_grad()
def validation_loss(model, log_m, ref, target_tau=1.0):
    pts, a, b, mstar, _ = ref
    nodes = torch.from_numpy(pts)
    p, q = terms(model, log_m, nodes, nodes)

    def integral(weights, potential):
        keep = weights > 0
        return (
            np.exp(np.logaddexp.reduce(np.log(weights[keep]) - potential.numpy()[keep]))
            - 1
        )

    eps = float(model.epsilon)
    objective = (
        eps * log_m.exp().item()
        + integral(a, p)
        + target_tau * integral(b, q / target_tau)
    )
    return float(objective), float(
        objective - ((eps + 1 + target_tau) * mstar - 1 - target_tau)
    )


def fit(task, seed, folder, ref, eps=1.0, target_tau=1.0, components=10, *, noise=NOISE, steps=20000, restart_at=None):
    file = folder / f"light_seed{seed}.pt"
    torch.manual_seed(seed)
    model = ULightOT(
        dim=2,
        k_potentials=components,
        l_potentials=components,
        epsilon=eps,
        is_diagonal=True,
        sampling_batch_size=128,
    ).double()
    log_m = torch.zeros((), dtype=torch.float64, requires_grad=True)
    if file.exists():
        state = torch.load(file, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        return model, state
    src, tgt = samplers(task, noise, 100 * seed, "cpu")
    model.init_r_by_samples(tgt.sample(components).double())
    opt = torch.optim.Adam([*model.parameters(), log_m], lr=1e-3)
    history = []
    # Float64 evaluation avoids cancellation during the notebook's warm-up.
    with Phase(cuda=False) as fit_time:
        for i in range(steps):
            if i == restart_at:
                opt = torch.optim.Adam([*model.parameters(), log_m], lr=1e-3)
            tau = 1000.0 if i < 2000 else 1.0
            x, y = src.sample(128).double(), tgt.sample(128).double()
            phi, psi = terms(model, log_m, x, y)
            ty = tau if i < 2000 else target_tau
            loss = (
                eps * log_m.exp()
                + tau * torch.expm1(-phi / tau).mean()
                + ty * torch.expm1(-psi / ty).mean()
            )
            if not torch.isfinite(loss):
                raise ArithmeticError(f"Nonfinite objective: {task}, {seed}, {i}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if i == 0 or (i + 1) % 50 == 0:
                row = dict(
                    step=i + 1, loss=loss.item(), tau=tau, mass=log_m.exp().item()
                )
                if (i + 1) % 1000 == 0:
                    row["validation_loss"], row["reference_excess"] = validation_loss(
                        model, log_m, ref, target_tau
                    )
                history.append(row)
    state = dict(
        model=model.state_dict(),
        log_mass=log_m.item(),
        history=history,
        fit_s=fit_time.seconds,
        fit_rss_mib=fit_time.rss_mb,
        upstream=COMMIT,
    )
    tmp = file.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(file)
    return model, state


def run(task):
    p = artifact_dir(task) / "results" / "study"
    p.mkdir(parents=True, exist_ok=True)
    models = artifact_dir(task) / "models" / "light"
    models.mkdir(exist_ok=True)
    reference = GridPlan(task, 1, 1, NOISE, 72, False)
    ref = native_reference(task)
    ref_coarse = native_reference(task, 64)
    rows = []
    hist = []
    for seed in SEEDS:
        torch.set_num_threads(1)
        model, state = fit(task, seed, models, ref)
        torch.set_num_threads(4)
        x, y = split(task, seed, 12_000_000, 1024)
        torch.manual_seed(13_000_000 + seed)
        with Phase(cuda=False) as timing:
            draw = model(x.double()).float()
        torch.manual_seed(14_000_000 + seed)
        cond = (
            model(x[:128].repeat_interleave(32, 0).double()).float().reshape(128, 32, 2)
        )
        stats = quantities(task, x, y, draw, cond, reference)
        torch.manual_seed(27_000_000 + seed)
        with torch.no_grad():
            native_x = torch.distributions.MixtureSameFamily(
                torch.distributions.Categorical(logits=model.get_log_beta()),
                torch.distributions.Independent(
                    torch.distributions.Normal(
                        model.get_mu(), (model.epsilon * model.get_Sigma()).sqrt()
                    ),
                    1,
                ),
            ).sample((32768,))
            native_y = model(native_x)
        mass = math.exp(state["log_mass"])
        probability = task_event(task, native_y.numpy()).mean()
        rows.append(
            dict(
                method=LIGHT,
                seed=seed,
                setting="direct",
                **stats,
                infer_s=timing.seconds,
                infer_rss_mib=timing.rss_mb,
                solver_s=state["fit_s"],
                solver_rss_mib=state["fit_rss_mib"],
                solver_gpu_mib=0.0,
                native_mass=mass,
                native_event=probability,
                native_event_mass=mass * probability,
                reference_mass=ref[3],
                reference_event=ref[4],
                coarse_mass=ref_coarse[3],
                coarse_event=ref_coarse[4],
            )
        )
        hist.extend(dict(seed=seed, **h) for h in state["history"])
        if seed == 42:
            common = np.load(artifact_dir(task) / "results/postfit/samples.npz")
            np.testing.assert_array_equal(common["source"], x.numpy())
            np.savez_compressed(
                p / "light_samples.npz", source=x.numpy(), endpoints=draw.numpy()
            )
        print(task, seed, "W2", stats["w2"], "native mass", mass, flush=True)
    pd.DataFrame(rows).to_csv(p / "light_metrics.csv", index=False)
    pd.DataFrame(hist).to_csv(p / "light_history.csv", index=False)


def extend_spiral(seeds=SEEDS):
    """Optimizer-restart diagnostic for the three archived spiral mixtures."""
    torch.set_num_threads(1)
    directory = artifact_dir(SWISS)
    ref = native_reference(SWISS)
    rows = []
    for seed in seeds:
        model, state = fit(SWISS, seed, directory / "models/light", ref)
        mass = torch.tensor(state["log_mass"], dtype=torch.float64, requires_grad=True)
        src, tgt = samplers(SWISS, NOISE, 32_000_000 + seed, "cpu")
        opt = torch.optim.Adam([*model.parameters(), mass], lr=1e-3)
        for step in range(20001):
            if step % 1000 == 0:
                loss, excess = validation_loss(model, mass, ref)
                rows.append(
                    dict(
                        seed=seed,
                        step=20000 + step,
                        objective=loss,
                        excess=excess,
                        mass=mass.exp().item(),
                    )
                )
            if step == 20000:
                break
            phi, psi = terms(
                model, mass, src.sample(128).double(), tgt.sample(128).double()
            )
            loss = mass.exp() + torch.expm1(-phi).mean() + torch.expm1(-psi).mean()
            if not torch.isfinite(loss):
                raise ArithmeticError(
                    f"Nonfinite continuation loss for seed {seed} at {step}"
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        x, y = split(SWISS, seed, 12_000_000, 1024)
        torch.manual_seed(13_000_000 + seed)
        draw = model(x.double()).float()
        torch.manual_seed(14_000_000 + seed)
        cond = model(x[:128].repeat_interleave(32, 0).double()).float().view(128, 32, 2)
        reference = GridPlan(SWISS, 1, 1, NOISE, 72, False)
        metrics = quantities(SWISS, x, y, draw, cond, reference)
        folder = directory / "results/study"
        pd.DataFrame([dict(seed=seed, **metrics)]).to_csv(
            folder / f"light_extended_test_{seed}.csv", index=False
        )
        torch.save(
            dict(model=model.state_dict(), log_mass=mass.item()),
            directory / f"models/light/continued_seed{seed}.pt",
        )
        print("spiral extension", seed, rows[-1], flush=True)
        pd.DataFrame([row for row in rows if row["seed"] == seed]).to_csv(
            folder / f"light_extended_history_{seed}.csv", index=False
        )


if __name__ == "__main__":
    run(SWISS)
    extend_spiral()
