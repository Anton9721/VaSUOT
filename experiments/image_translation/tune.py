"""Fit the same SU dual at several target penalties with an independent selection split."""

import argparse
import json
import math
import time

import numpy as np
import torch
from .train import DATA, EPS, RESULTS, ROOT, SEED, network

from vasuot.config import OptimizerConfig, TrainingConfig
from vasuot.objectives import SemiUnbalancedVarEOTObjective
from vasuot.samplers import TensorSampler
from vasuot.trainer import VaSUOTTrainer

STUDY = RESULTS / "quality"
CACHE = ROOT / "checkpoints" / "alae_quality"
PENALTIES = (256, 16, 64, 1024)
STEPS = (5000, 10000, 20000)
GROUPS = ("male", "female")


def folds(full=False):
    labels = np.load(DATA / "gender.npy").reshape(-1)[:60000]
    rng = np.random.default_rng(20261210)
    train, val = [], []
    for group in GROUPS:
        indices = np.flatnonzero(labels == group)
        perm = rng.permutation(indices)
        val.append(perm[:1536])
        train.append(indices if full else perm[1536:])
    return train, val


class ScaledPotential(torch.nn.Module):
    """Optimize h = tau*g; the objective and ULA still consume g."""

    def __init__(self, tau):
        super().__init__()
        self.h = network()
        self.tau = tau

    def forward(self, x):
        return self.h(x) / self.tau

    def plain_state(self):
        state = self.h.state_dict()
        for key in ["network.6.weight", "network.6.bias"]:
            state[key] = state[key] / self.tau
        return state


def run_dir(tau, seed, full, recipe="constant"):
    parent = "refit" if full else ("selection" if recipe == "constant" else recipe)
    return CACHE / parent / f"tau{tau}_s{seed}"


def fit(
    tau, seed, limit, full=False, recipe="constant", *, train_ids=None, folder=None
):
    if folder is None:
        folder = run_dir(tau, seed, full, recipe)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / f"step{limit}.pt").is_file():
        return
    torch.manual_seed(seed)
    codes = np.load(DATA / "latents.npy", mmap_mode="r")
    if train_ids is None:
        it, iv = folds(full)
    else:
        if not full:
            raise ValueError("Explicit training domains require a full refit")
        it, iv = train_ids, []
    samplers = [
        TensorSampler(torch.from_numpy(codes[ix]).cuda(), replacement=False)
        for ix in it
    ]
    validation = [torch.from_numpy(codes[ix[:256]]).cuda() for ix in iv]
    noise = torch.randn(
        256,
        256,
        512,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(887),
    )
    loss = SemiUnbalancedVarEOTObjective(
        eps=EPS, tau=tau, num_noise_samples=256, exp_clip=30
    )
    config = TrainingConfig(
        num_steps=limit, batch_size=256, seed=seed, track_peak_memory=False
    )
    opt = OptimizerConfig(
        learning_rate=3e-4,
        betas=(0.7, 0.8),
        weight_decay=1e-4,
        grad_clip_norm=10.0 if recipe == "decay" else 1e5,
    )
    trainer = VaSUOTTrainer.from_config(
        potential=ScaledPotential(tau),
        normalizer=network(),
        objective=loss,
        optimizer_config=opt,
        training_config=config,
        ema_momentum=0.999,
    )
    resume = folder / "resume.pt"
    previous_time = 0.0
    if resume.is_file():
        state = torch.load(resume, weights_only=True, map_location="cpu")
        for model, key in [
            (trainer.potential, "g"),
            (trainer.inference_potential, "ema"),
            (trainer.normalizer, "xi"),
        ]:
            model.load_state_dict(state[key])
        trainer.optimizer.load_state_dict(state["optimizer"])
        torch.cuda.set_rng_state(state["rng"])
        trainer.step = state["step"]
        previous_time = state["elapsed"]
    started = time.perf_counter()
    with (folder / "trace.jsonl").open("a" if trainer.step else "w") as f:
        for i in range(trainer.step + 1, limit + 1):
            if recipe == "decay":
                phase = min(1.0, max(0.0, (i - 5000) / 15000))
                lr = 3e-5 + (3e-4 - 3e-5) * (1 + math.cos(math.pi * phase)) / 2
                for group in trainer.optimizer.param_groups:
                    group["lr"] = lr
            if recipe == "cooldown" and i == 20001:
                for group in trainer.optimizer.param_groups:
                    group["lr"] = 1e-5
            step = trainer.train_step(*samplers)
            if i == 1 or i % 250 == 0:
                row = {
                    "step": i,
                    "train_loss": step.loss,
                    "gradient": step.gradient_norm,
                    "learning_rate": trainer.optimizer.param_groups[0]["lr"],
                    "partition_clip": step.partition_clipped_fraction,
                    "target_clip": step.target_clipped_fraction,
                    "elapsed_s": previous_time + time.perf_counter() - started,
                }
                if i % 1000 == 0 and not full:
                    with torch.no_grad():
                        val = loss(
                            *validation,
                            trainer.potential,
                            trainer.normalizer,
                            noise=noise,
                        )
                        log_mass = torch.logsumexp(
                            trainer.inference_potential(validation[1])
                            .double()
                            .flatten(),
                            0,
                        ) - np.log(256)
                    row.update(
                        validation_online_loss=val.loss.item(),
                        validation_clip=val.partition_clipped_fraction.item(),
                        target_log_mass=log_mass.item(),
                    )
                print(json.dumps(row), file=f, flush=True)
            if i in STEPS or i == limit or i % 10000 == 0:
                potential = trainer.inference_potential.plain_state()
                ck = {
                    "potential": potential,
                    "step": i,
                    "tau": tau,
                    "eps": EPS,
                    "seed": seed,
                    "full": full,
                    "recipe": recipe,
                }
                tmp = folder / "checkpoint.tmp"
                torch.save(ck, tmp)
                tmp.replace(folder / f"step{i}.pt")
                torch.save(
                    {
                        "g": trainer.potential.state_dict(),
                        "ema": trainer.inference_potential.state_dict(),
                        "xi": trainer.normalizer.state_dict(),
                        "optimizer": trainer.optimizer.state_dict(),
                        "rng": torch.cuda.get_rng_state(),
                        "step": i,
                        "elapsed": previous_time + time.perf_counter() - started,
                    },
                    tmp,
                )
                tmp.replace(resume)
                print(
                    "full" if full else "selection",
                    tau,
                    seed,
                    i,
                    round(row["elapsed_s"]),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--taus", type=int, nargs="+", default=PENALTIES)
    p.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--full", action="store_true")
    p.add_argument(
        "--recipe", choices=("constant", "decay", "cooldown"), default="constant"
    )
    args = p.parse_args()
    if args.full:
        args.recipe = json.loads((STUDY / "selection.json").read_text())["winner"].get(
            "recipe", "constant"
        )
    for seed in args.seeds:
        for tau in args.taus:
            fit(tau, seed, args.steps, args.full, args.recipe)
