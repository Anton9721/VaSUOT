"""Run from the repository root with python -m experiments.class_imbalance.run."""

import argparse
import csv
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.collections import LineCollection
import torch

from .plot_style import COLORS, save_figure, scientific_style, style_axes

from baselines import ULightOTBaseline, make_vareot
from src.config import ModelConfig, OptimizerConfig, TrainingConfig
from src.inference import ULASampler
from src.metrics import component_masses, transport_cost, wasserstein2_distance
from src.models import build_scalar_mlp
from src.objectives import SemiUnbalancedVarEOTObjective
from src.samplers import GaussianMixtureSampler
from src.trainer import VaSUOTTrainer


def mixtures(device="cpu"):
    centers = torch.tensor([[-3., 0.], [1., 0.]], device=device)
    cov = (0.1 * torch.eye(2, device=device)).repeat(2, 1, 1)
    source = GaussianMixtureSampler(centers + centers.new_tensor([0., 3.]), cov)
    target = GaussianMixtureSampler(centers, cov, weights=centers.new_tensor([0.9, 0.1]))
    return source, target, centers


def solve(args, eps, tau, k, widths, evaluation):
    torch.manual_seed(args.seed)
    source, target, centers = mixtures(args.device)
    if tau is None:
        trainer = make_vareot(source, target, eps, device=args.device, seed=args.seed,
                              steps=args.steps, batch=args.batch, k=k, width=widths[0])
        start = time.perf_counter()
        for _ in range(trainer.config.epoch):
            trainer.train_step()
        if torch.device(args.device).type == "cuda":
            torch.cuda.synchronize(args.device)
        elapsed = time.perf_counter() - start
        x, ref = evaluation
        start = time.perf_counter()
        y = trainer.sample_pi_given_x(x).cpu()
        inference = time.perf_counter() - start
        return x.cpu(), y, dict(method="VarEOT", eps=eps, tau=None, device=args.device,
                       seed=args.seed, steps=trainer.config.epoch, batch=trainer.config.batch_size,
                       K=trainer.config.K, width_g=widths[0], width_xi=widths[1],
                       left=float(component_masses(y, centers)[0]), cost=transport_cost(x.cpu(), y),
                       W2=wasserstein2_distance(y, ref), train_seconds=elapsed,
                       inference_seconds=inference, final_loss=None, max_gradient_norm=None)
    nets = [build_scalar_mlp(ModelConfig(2, [width] * 3)).to(args.device) for width in widths]
    objective = SemiUnbalancedVarEOTObjective(eps=eps, tau=tau, num_noise_samples=k, exp_clip=20)
    trainer = VaSUOTTrainer.from_config(
        potential=nets[0], normalizer=nets[1], objective=objective,
        optimizer_config=OptimizerConfig(learning_rate=3e-4, betas=(0.7, 0.8)),
        training_config=TrainingConfig(device=args.device, batch_size=args.batch),
        ema_momentum=0.999,
    )
    started = time.perf_counter()
    for _ in range(args.steps):
        step = trainer.train_step(source, target)
        if not math.isfinite(step.loss) or not math.isfinite(step.gradient_norm):
            raise FloatingPointError(f"Training diverged at step {step.step}, eps={eps}, tau={tau}")
    train_seconds = time.perf_counter() - started
    x, ref = evaluation
    sampler = ULASampler(eps=eps, tau=tau, step_size=0.001, num_steps=1000, score_clip=1e7)
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 2)
    start_inference = time.perf_counter()
    y = sampler.sample_conditional(x, trainer.inference_potential, generator=generator)[:, 0].cpu()
    inference_seconds = time.perf_counter() - start_inference
    metrics = dict(method="SU-VarEOT", eps=eps, tau=tau,
                   device=args.device, seed=args.seed, steps=args.steps, batch=args.batch, K=k, width_g=widths[0],
                   width_xi=widths[1], left=float(component_masses(y, centers)[0]),
                   cost=transport_cost(x.cpu(), y), W2=wasserstein2_distance(y, ref),
                   train_seconds=train_seconds, inference_seconds=inference_seconds,
                   final_loss=step.loss, max_gradient_norm=max(s.gradient_norm for s in trainer.history))
    return x.cpu(), y, metrics


def solve_light(args, eps, tau, evaluation):
    source, target, centers = mixtures(args.device)
    trainer = ULightOTBaseline(source, target, eps, tau, device=args.device, seed=args.seed)
    start = time.perf_counter()
    for _ in range(args.light_steps):
        loss = trainer.train_step()
    mass = trainer.log_m.exp().item()
    elapsed = time.perf_counter() - start
    _, ref = evaluation
    start = time.perf_counter()
    x = trainer.model.sample_marginal(len(ref))
    y = trainer.model(x).cpu()
    inference = time.perf_counter() - start
    return x.cpu(), y, dict(method="U-LightOT", eps=eps, tau=tau, seed=args.seed,
                   steps=args.light_steps, batch=128, device=args.device, mass=mass,
                   left=float(component_masses(y, centers)[0]), cost=transport_cost(x.cpu(), y),
                   W2=wasserstein2_distance(y, ref), train_seconds=elapsed,
                   inference_seconds=inference, final_loss=loss.item())


def collage(groups, results, evaluation, path):
    with scientific_style():
        fig, axes = plt.subplots(len(groups), len(groups[0]), figsize=(4*len(groups[0]), 3.2*len(groups)),
                                 sharex=True, sharey=True, layout="constrained")
        _, target = evaluation
        palette = ListedColormap([COLORS["blue"], COLORS["red"]])
        rows = []
        for keys, panels in zip(groups, axes):
            for key, ax in zip(keys, panels):
                x, y, row = results[key]
                rows.append(row)
                ax.scatter(*target.T, s=8, facecolors="none", edgecolors=COLORS["gray"], linewidths=0.55)
                ax.scatter(*y.T, s=5, c=(x[:, 0] > -1).cpu(), cmap=palette, vmin=0, vmax=1, alpha=0.65)
                segments = torch.stack((x[:40], y[:40]), dim=1)
                ax.add_collection(LineCollection(segments.numpy(), colors=COLORS["gray"], alpha=0.45, linewidths=0.9))
                outside = ((y[:, 0] < -4.5) | (y[:, 0] > 2.5) | (y[:, 1] < -1.5) | (y[:, 1] > 4.5)).float().mean().item()
                row["outside_fraction"] = outside
                if outside > 0.01:
                    ax.text(.06, .94, f"{outside:.0%} outside frame",
                            transform=ax.transAxes, va="top", fontsize=12)
                ax.set_aspect("equal", adjustable="box")
                tau = "" if row["tau"] is None else rf'   $\tau={row["tau"]:g}$'
                style_axes(
                    ax,
                    xlim=(-4.5, 2.5), ylim=(-1.5, 4.5),
                    title=rf'{row["method"]}   $\varepsilon={row["eps"]:g}$' + tau,
                    xlabel=rf'Left {row["left"]:.0%}    Cost {row["cost"]:.3g}    $W_2$ {row["W2"]:.3g}',
                )
                ax.tick_params(labelsize=12)
                ax.xaxis.label.set_size(14)
                ax.title.set_size(16)
        fig.suptitle("Gaussian mixtures 50/50 to 90/10 | endpoints and 40 sampled pairs\nBlue/red: left/right source component by nearest center")
        save_figure(fig, path.with_suffix(".png"))
        save_figure(fig, path.with_suffix(".pdf"))
        plt.close(fig)
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", choices=("both", "grid", "ulight", "K", "width"), default="both")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--light-steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results" / "class_mixtures")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.k, args.width) < 1:
        parser.error("steps, batch, k and width must be positive")
    if args.series in ("both", "ulight") and args.light_steps <= 2000:
        parser.error("light-steps must include updates after the 2000-step warmup")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed + 1)
    source, target, _ = mixtures()
    evaluation = source.sample(768).to(args.device), target.sample(768)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.series in ("K", "width"):
        configs = [(k, (args.width, args.width)) for k in (32, 64, 128, 256)]
        if args.series == "width":
            configs = [(args.k, widths) for widths in
                       [(64, 128), (128, 128), (256, 128), (128, 64), (128, 256)]]
        rows = [solve(args, 0.5, 1., k, widths, evaluation)[2] for k, widths in configs]
        with (args.output / f"{args.series}_seed{args.seed}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return
    results = {}
    grid = [[(eps, tau, "SU") for tau in (1, 10, 100)] + [(eps, None, "Var")]
            for eps in (.01, .1, 1.)]
    pairs = [[(eps, tau, method) for method in ("SU", "Light")]
             for eps in (.1, 1.) for tau in (10, 1)]
    for name, groups in [("vareot", grid), ("ulight", pairs)]:
        if args.series == "grid" and name != "vareot" or args.series == "ulight" and name != "ulight":
            continue
        for group in groups:
            for key in group:
                if key in results:
                    continue
                eps, tau, method = key
                if method == "Light":
                    result = solve_light(args, eps, tau, evaluation)
                else:
                    result = solve(args, eps, tau, args.k, (args.width, args.width), evaluation)
                results[key] = result
                print(result[2], flush=True)
        collage(groups, results, evaluation, args.output / f"{name}_seed{args.seed}")


if __name__ == "__main__":
    main()
