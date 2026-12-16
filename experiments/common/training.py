"""Shared neural configurations, timing and variational training utilities."""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import psutil
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from config import ModelConfig, ObjectiveConfig, OptimizerConfig, TrainingConfig
from inference import ULASampler
from models import build_scalar_mlp
from objectives import SemiUnbalancedVarEOTObjective
from samplers import GaussianMixtureSampler
from trainer import VaSUOTTrainer, build_optimizer

SOURCE = [[-1.0, -0.35], [1.0, -0.35]]
TARGET = [[-1.0, 0.35], [1.0, 0.35]]
SIGMA = 0.35
SEEDS = (42, 137, 271)
SU, BAL, EG = "SU-VarEOT", "VarEOT", "SU-EgNOT"
STEPS, BATCH = 2200, 64
EMA, CLIP = 0.999, 20.0
BASE_OPT = OptimizerConfig(learning_rate=3e-4, betas=(0.7, 0.8))
WEIGHTS = HERE / "models"


@dataclass(frozen=True)
class Run:
    method: str = SU
    seed: int = 42
    eps: float = 1.0
    tau: float = 1.0
    k: int = 32
    g_width: int = 256
    xi_width: int = 256

    @property
    def key(self):
        name = f"{self.method}_s{self.seed}_e{self.eps:g}"
        if self.method != BAL:
            name += f"_t{self.tau:g}"
        name += f"_k{self.k}_g{self.g_width}_xi{self.xi_width}"
        return name


def design():
    base = Run()
    jobs = [replace(base, seed=s, method=m) for s in SEEDS for m in (SU, BAL, EG)]
    jobs += [replace(base, seed=s, tau=t) for s in SEEDS for t in (0.25, 4.0)]
    jobs += [replace(base, eps=e) for e in (0.5, 1.5)]
    jobs += [replace(base, k=k) for k in (64, 128, 256)]
    jobs += [replace(base, g_width=w) for w in (64, 128)]
    jobs += [replace(base, xi_width=w) for w in (64, 128)]
    return jobs


def distributions(seed, device):
    def generator(offset):
        return torch.Generator(device=device).manual_seed(seed + offset)
    def mixture(means, weights, offset):
        return GaussianMixtureSampler(
            torch.tensor(means, device=device), torch.eye(2, device=device) * SIGMA**2,
            weights=torch.tensor(weights, device=device), generator=generator(offset))
    return mixture(SOURCE, [0.5, 0.5], 1), mixture(TARGET, [0.9, 0.1], 2)


class Phase:
    """Synchronized wall time, sampled process RSS and PyTorch CUDA allocations."""
    def __init__(self, cuda=True):
        self.cuda = cuda

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.stop = threading.Event()
        self.process = psutil.Process()
        self.rss = self.process.memory_info().rss
        def observe():
            while not self.stop.wait(0.01):
                self.rss = max(self.rss, self.process.memory_info().rss)
        self.thread = threading.Thread(target=observe, daemon=True)
        self.thread.start()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.cuda:
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.start
        self.stop.set()
        self.thread.join()
        self.rss_mb = max(self.rss, self.process.memory_info().rss) / 2**20
        self.cuda_mb = torch.cuda.max_memory_allocated() / 2**20 if self.cuda else 0.


def network(width):
    return build_scalar_mlp(ModelConfig(2, [width] * 3)).cuda()


def fit_baseline(run, src, tgt, g, xi, *, budget=STEPS, monitor=None, target_batch_size=BATCH):
    """Balanced variational loss or sampled gradient of PDF weak dual (23)."""
    import copy
    ema = copy.deepcopy(g).requires_grad_(False)
    params = list(g.parameters())
    if run.method == BAL:
        params += list(xi.parameters())
    opt = build_optimizer(params, BASE_OPT)
    sampler = ULASampler(eps=run.eps, tau=run.tau, step_size=0.08, num_steps=24)
    history = []
    for step in range(1, budget + 1):
        x, y = src.sample(BATCH), tgt.sample(target_batch_size)
        opt.zero_grad(set_to_none=True)
        if run.method == BAL:
            z = torch.randn(BATCH, run.k, 2, device="cuda")
            a = xi(x)
            logits = g(x[:, None] + math.sqrt(run.eps) * z).squeeze(-1) / run.eps - a
            loss = run.eps * (a.mean() + logits.double().clamp(max=CLIP).exp().mean()) - g(y).mean()
        else:
            # Stop gradients through the chain: d log Z / dg is an expectation under q_g.
            generated = sampler.sample_conditional(x, g).detach()
            loss = run.tau * (g(y).double().clamp(max=CLIP).exp().mean() - g(generated).mean())
        if not torch.isfinite(loss):
            raise FloatingPointError(run.key)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0, error_if_nonfinite=True)
        if run.method == BAL:
            torch.nn.utils.clip_grad_norm_(xi.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(g.parameters()), 1 - EMA)
        if step == 1 or step % 50 == 0:
            history.append(dict(step=step, loss=loss.item(), gradient_norm=norm.item()))
        if monitor is not None and monitor(step, ema):
            break
    return ema, history

