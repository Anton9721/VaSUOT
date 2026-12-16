"""Shared design for target contamination and Gaussian-to-noisy-spiral runs."""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
from experiments.gaussian_to_swiss_roll.training import Run, SEEDS, SU, BAL, EG, design
from vasuot.models import MLP
from vasuot.samplers import GaussianMixtureSampler, StandardNormalSampler, SwissRollSampler

IMB = "gaussian_mixture_imbalance"
OUT, SWISS = "target_outlier", "gaussian_to_swiss_roll"
NORMAL_SPIRAL = "swiss_roll_normal_noise"
NOISE, HIGH = 0.8, 1.6
OUTLIER_X, BOUNDARY, SIGMA = 3.0, 1.5, 0.35


def samplers(task, noise, seed, device):
    def rng(offset):
        return torch.Generator(device=device).manual_seed(seed + offset)

    if task == IMB:
        from experiments.gaussian_to_swiss_roll.training import distributions

        return distributions(seed, device)
    if task == NORMAL_SPIRAL:
        from experiments.gaussian_to_swiss_roll.swiss_normal_geometry import NormalSpiralSampler

        return (
            StandardNormalSampler(2, device=device, generator=rng(1)),
            NormalSpiralSampler(noise, device=device, seed=seed+2),
        )
    if task == SWISS:
        return (
            StandardNormalSampler(2, device=device, generator=rng(1)),
            SwissRollSampler(noise=noise, device=device, seed=seed + 2),
        )

    def mixture(means, weights, offset):
        return GaussianMixtureSampler(
            torch.tensor(means, device=device),
            torch.eye(2, device=device) * SIGMA**2,
            weights=torch.tensor(weights, device=device),
            generator=rng(offset),
        )

    return (
        mixture([[0.0, -0.35]], [1.0], 1),
        mixture([[0.0, 0.35], [OUTLIER_X, 0.35]], [0.95, 0.05], 2),
    )


def jobs(task):
    result = [(r, NOISE) for r in design() if task == IMB or r.method in (SU, BAL)]
    if task == SWISS:
        result += [(Run(method=m, seed=s), HIGH) for m in (SU, BAL) for s in SEEDS]
    return result


def artifact_dir(task):
    return ROOT / task / "extended" if task == IMB else ROOT / task


def weight_dir(task, noise):
    base = artifact_dir(task) / "models"
    return base if noise == NOISE else base / "high_noise"


MIN_STEPS, MAX_STEPS = 6000, 18000
BARY_TOL, TV_TOL = 0.035, 0.025


class RatioPotential(MLP):
    """Unbounded log ratio whose target exponential has linear positive tails."""

    def forward(self, x):
        return torch.asinh(super().forward(x))


def potential_model(run):
    cls = MLP if run.method == BAL else RatioPotential
    return cls(2, [run.g_width] * 3)


class Stability:
    """Independent validation of the EMA conditional law by 2D quadrature."""

    def __init__(self, task, r, noise):
        self.run = r
        src, tgt = samplers(task, noise, 3_000_000 + r.seed, "cpu")
        x = src.sample(128).cuda()
        self.y = tgt.sample(2048).cuda()
        axis = -4.5 + (torch.arange(64, device="cuda") + 0.5) * 9 / 64
        self.grid = torch.cartesian_prod(axis, axis)
        self.edge = self.grid.abs().amax(1) > 4.35
        self.cost = torch.cdist(x, self.grid).square() * 0.5
        self.prev = None
        self.early = None
        self.trace = []
        self.streak = 0

    @torch.no_grad()
    def __call__(self, step, potential):
        if step % 1000 and step != 2200:
            return False
        if step == 2200:
            self.early = {k: v.detach().cpu().clone() for k, v in potential.state_dict().items()}
            return False
        r = self.run
        energy = potential(self.grid).flatten() * (-1 if r.method == BAL else r.tau)
        prob = torch.softmax(-(self.cost + energy) / r.eps, dim=1)
        if not torch.isfinite(prob).all():
            raise FloatingPointError("Nonfinite validation Gibbs law")
        edge_mass = prob[:, self.edge].sum(1).mean().item()
        ratio_log = None
        if r.method != BAL:
            target_values = potential(self.y).flatten().double()
            ratio_log = (torch.logsumexp(target_values, 0) - math.log(len(self.y))).item()
        healthy = edge_mass < 0.005 and (ratio_log is None or abs(ratio_log) < 0.8)
        tv = drift = None
        if self.prev is not None:
            diff = prob - self.prev
            tv = (0.5 * diff.abs().sum(1).mean()).item()
            drift = (diff @ self.grid).square().sum(1).mean().sqrt().item()
            stable = drift < BARY_TOL and tv < TV_TOL and healthy
            self.streak = self.streak + 1 if stable else 0
        self.trace.append(
            dict(
                step=step,
                bary_rms=drift,
                tv=tv,
                edge_mass=edge_mass,
                log_density_ratio_norm=ratio_log,
                streak=self.streak,
            )
        )
        self.prev = prob
        return step >= MIN_STEPS and self.streak >= 2


def train_long(task, r, noise, *, target_batch_size=64, output_dir=None, on_checkpoint=None, stop_at=None):
    from experiments.gaussian_to_swiss_roll.training import (
        network,
        fit_baseline,
        Phase,
        VaSUOTTrainer,
        SemiUnbalancedVarEOTObjective,
        ObjectiveConfig,
        TrainingConfig,
        EMA,
        CLIP,
        BATCH,
        BASE_OPT,
    )

    directory = weight_dir(task, noise) if output_dir is None else output_dir
    directory.mkdir(exist_ok=True, parents=True)
    file = directory / (r.key + ".pt")
    if file.exists():
        return
    torch.manual_seed(r.seed)
    src, tgt = samplers(task, noise, r.seed * 100, "cuda")
    monitor = Stability(task, r, noise)
    if stop_at is not None and not (MIN_STEPS <= stop_at <= MAX_STEPS and stop_at % 1000 == 0):
        raise ValueError("Fixed audit horizon must be a validation checkpoint within the budget")

    def check(step, potential):
        should_stop = monitor(step, potential)
        if on_checkpoint is not None:
            on_checkpoint(step, potential, g, xi)
        return should_stop if stop_at is None else step == stop_at

    with Phase() as phase:
        g = potential_model(r).cuda()
        xi = None if r.method == EG else network(r.xi_width)
        if r.method == SU:
            trainer = VaSUOTTrainer.from_config(
                potential=g,
                normalizer=xi,
                objective=SemiUnbalancedVarEOTObjective.from_config(
                    ObjectiveConfig(r.eps, r.tau, r.k, CLIP)
                ),
                optimizer_config=BASE_OPT,
                training_config=TrainingConfig(batch_size=BATCH, track_peak_memory=False),
                ema_momentum=EMA,
            )
            ema = trainer.inference_potential
            for _ in range(MAX_STEPS):
                h = trainer.train_step(src, tgt, target_batch_size=target_batch_size)
                if check(h.step, ema):
                    break
            history = [asdict(h) for h in trainer.history if h.step == 1 or h.step % 50 == 0]
        elif r.method == EG:
            from experiments.gaussian_to_swiss_roll.mcmc_baseline import fit_mcmc

            ema, history = fit_mcmc(
                r, src, tgt, g, MAX_STEPS, check, target_batch_size=target_batch_size
            )
        else:
            ema, history = fit_baseline(
                r,
                src,
                tgt,
                g,
                xi,
                budget=MAX_STEPS,
                monitor=check,
                target_batch_size=target_batch_size,
            )
    steps = monitor.trace[-1]["step"]
    record = dict(
        protocol="extended-mh-v1" if r.method == BAL else "extended-ratio-v2",
        config=asdict(r),
        task=task,
        noise=noise,
        steps=steps,
        batch=BATCH,
        target_batch=target_batch_size,
        history=history,
        validation=monitor.trace,
        stable=monitor.streak >= 2,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        solver_s=phase.seconds,
        solver_rss_mib=phase.rss_mb,
        solver_gpu_mib=phase.cuda_mb,
    )
    state = dict(potential=ema.cpu().state_dict(), record=record)
    if r == Run(seed=r.seed, method=r.method) and noise == NOISE:
        state["early_potential"] = monitor.early
    temp = file.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(file)
    print(
        f"Finished {task}/{r.key}: {steps} updates, stable={record['stable']}, {phase.seconds:.1f}s",
        flush=True,
    )


def retry_capped_fits(task):
    """Retain capped runs, then retry with more independent target observations."""
    import shutil

    for r, noise in jobs(task):
        file = weight_dir(task, noise) / (r.key + ".pt")
        original = torch.load(file, map_location="cpu", weights_only=True)
        a = original["record"]
        if a["stable"]:
            continue
        # Increasing N1 reduces noise in the target expectation without changing
        # N0, K, the input laws or the independent validation/stopping checks.
        diag = (
            artifact_dir(task) / "diagnostics" / ("high_noise" if noise == HIGH else "base_noise")
        )
        old_dir, retry_dir = diag / "capped", diag / "large_target_batch"
        old_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, old_dir / file.name)
        train_long(task, r, noise, target_batch_size=4096, output_dir=retry_dir)
        improved = torch.load(retry_dir / file.name, map_location="cpu", weights_only=True)
        b = improved["record"]
        if not b["stable"]:
            print(f"Target-batch retry also reached its cap: {r.key}", flush=True)
            continue
        b["prior_attempt"] = dict(
            steps=a["steps"],
            solver_s=a["solver_s"],
            solver_gpu_mib=a["solver_gpu_mib"],
            solver_rss_mib=a["solver_rss_mib"],
            target_batch=a.get("target_batch", 64),
            final_validation=a["validation"][-1],
        )
        tmp = file.with_suffix(".retry")
        torch.save(improved, tmp)
        tmp.replace(file)


def fit(task):
    torch.set_num_threads(1)
    pending = [
        (r, noise)
        for r, noise in jobs(task)
        if not (weight_dir(task, noise) / (r.key + ".pt")).is_file()
    ]
    for r, noise in pending:
        print(task, noise, r.key, flush=True)
        train_long(task, r, noise)
    retry_capped_fits(task)
    print(f"{task}: {len(jobs(task))} checkpoints, {len(pending)} newly trained", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmarks", choices=(SWISS,), nargs="+")
    for task in parser.parse_args().benchmarks:
        fit(task)
