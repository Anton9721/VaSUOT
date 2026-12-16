"""MCMC gradient estimator for the semi-unbalanced weak dual.

A Gaussian independence MH move can traverse separated components. Local
Metropolis-adjusted Langevin moves then refine the sample. Both use the
current potential and preserve its exact conditional Gibbs law.
"""

import copy
import math

import torch
from experiments.gaussian_to_swiss_roll.training import BASE_OPT, BATCH, EMA, build_optimizer


class ConditionalChain:
    global_steps, local_steps, h = 16, 8, 0.04

    def __init__(self, g, eps, tau):
        self.g, self.eps, self.tau = g, eps, tau

    def logp_score(self, x, y):
        with torch.enable_grad():
            y = y.detach().requires_grad_(True)
            v = self.g(y).flatten()
            grad = torch.autograd.grad(v.sum(), y)[0]
        return (
            -((y.detach() - x).square().sum(1) / 2 + self.tau * v.detach()) / self.eps,
            (x - y.detach() - self.tau * grad.detach()) / self.eps,
        )

    def sample(self, x, noise, log_u):
        with torch.no_grad():
            proposals = x[None] + math.sqrt(2 * self.eps) * noise[: self.global_steps]
            pool = torch.cat((x[None], proposals))
            # Variance of the independence proposal is 2 eps.
            weights = (
                -((pool - x).square().sum(2) / 4 + self.tau * self.g(pool).squeeze(-1)) / self.eps
            )
            y, w = x, weights[0]
            for i in range(self.global_steps):
                accept = log_u[i] < weights[i + 1] - w
                y = torch.where(accept[:, None], proposals[i], y)
                w = torch.where(accept, weights[i + 1], w)
            logp, score = self.logp_score(x, y)
            for i in range(self.global_steps, self.global_steps + self.local_steps):
                candidate = y + self.h * score + math.sqrt(2 * self.h) * noise[i]
                lp2, s2 = self.logp_score(x, candidate)
                reverse = (y - candidate - self.h * s2).square().sum(1)
                forward = (candidate - y - self.h * score).square().sum(1)
                accept = log_u[i] < lp2 - logp + (forward - reverse) / (4 * self.h)
                y = torch.where(accept[:, None], candidate, y)
                logp = torch.where(accept, lp2, logp)
                score = torch.where(accept[:, None], s2, score)
            return y


class ReplayChain:
    """Replay the same fixed-shape CUDA kernels with fresh inputs and noise."""

    def __init__(self, chain):
        self.chain = chain
        self.x = torch.zeros(BATCH, 2, device="cuda")
        n = chain.global_steps + chain.local_steps
        self.noise = torch.empty(n, BATCH, 2, device="cuda").normal_()
        self.log_u = torch.empty(n, BATCH, device="cuda").uniform_().clamp_min_(1e-30).log_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            chain.sample(self.x, self.noise, self.log_u)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.y = chain.sample(self.x, self.noise, self.log_u)

    def draw(self, x):
        self.x.copy_(x)
        self.noise.normal_()
        self.log_u.uniform_().clamp_min_(1e-30).log_()
        self.graph.replay()
        return self.y


def fit_mcmc(run, src, tgt, g, budget, monitor, target_batch_size=BATCH):
    ema = copy.deepcopy(g).requires_grad_(False)
    opt = build_optimizer(g.parameters(), BASE_OPT)
    chain = ReplayChain(ConditionalChain(g, run.eps, run.tau))
    history = []
    for step in range(1, budget + 1):
        x, y = src.sample(BATCH), tgt.sample(target_batch_size)
        generated = chain.draw(x)
        opt.zero_grad(set_to_none=True)
        # The target exponential remains differentiable above the former hard cap.
        target = g(y).double().exp().mean()
        loss = run.tau * (target - g(generated).mean())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite SU-EgNOT weak-dual surrogate")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(g.parameters()), 1 - EMA)
        if step == 1 or step % 50 == 0:
            history.append(
                dict(
                    step=step,
                    loss=loss.item(),
                    gradient_norm=norm.item(),
                    target_exponential=target.item(),
                )
            )
        if monitor(step, ema):
            break
    return ema, history
