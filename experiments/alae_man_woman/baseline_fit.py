"""Fit the balanced VarEOT and diagonal U-LightOT FFHQ baselines."""

import argparse
import copy
import json
import math
import sys
import time

import numpy as np
import torch
from train import DATA, HERE, ROOT, network
from tune import folds

# isort: split
from samplers import TensorSampler

sys.path.insert(0, str(ROOT / "experiments"))
from vendor.ulight.ulight_ot import ULightOT

OUT = HERE / "comparison"
WEIGHTS = ROOT / "checkpoints" / "alae_comparison"
STEPS = 20000
EPS = 1.0
TAU = 256.0
SEEDS = (42, 137, 271)
METHODS = ("VarEOT", "U-LightOT")


def weights(method, seed):
    return WEIGHTS / f"{method}_s{seed}.pt"


def mixture():
    return ULightOT(
        dim=512,
        k_potentials=10,
        l_potentials=10,
        epsilon=EPS,
        is_diagonal=True,
        sampling_batch_size=128,
    )


def mixture_logits(x, centers, precision, log_weights):
    # Diagonal Gaussian log density per component without the shared normalizing constant.
    return (
        -0.5 * x.square() @ precision.T
        + x @ (centers * precision).T
        + log_weights
        - 0.5 * (centers.square() * precision).sum(-1)
    )


def light_terms(m, log_mass, x, y):
    # All covariance matrices are diagonal. The decomposition avoids a B × K × D tensor.
    s, sg = m.get_S(), m.get_Sigma()
    r, mu = m.get_r(), m.get_mu()
    alpha, beta = m.get_log_alpha(), m.get_log_beta().log_softmax(0)
    normal = -0.5 * x.shape[-1] * math.log(2 * math.pi)
    v = (
        mixture_logits(
            y, r, 1 / (EPS * s), alpha - 0.5 * (EPS * s).log().sum(-1)
        ).logsumexp(-1)
        + normal
    )
    u = (
        mixture_logits(
            x, mu, 1 / (EPS * sg), beta - 0.5 * (EPS * sg).log().sum(-1)
        ).logsumexp(-1)
        + normal
    )
    c = (x.square() @ s.T / (2 * EPS) + (x @ r.T) / EPS + alpha).logsumexp(-1)
    return EPS * (u + log_mass - c) + 0.5 * x.square().sum(
        -1
    ), EPS * v + 0.5 * y.square().sum(-1)


def fit(
    method,
    seed,
    *,
    train_ids=None,
    folder=None,
    tau=TAU,
    vareot_lr=3e-4,
    final_lr=None,
    clip_norm=1e5,
    beta2=0.8,
):
    dst = weights(method, seed) if folder is None else folder / f"{method}_s{seed}.pt"
    dst.parent.mkdir(exist_ok=True, parents=True)
    log_dir = OUT if folder is None else folder
    log_dir.mkdir(exist_ok=True, parents=True)
    if dst.exists():
        return
    torch.manual_seed(seed)
    device = "cuda"
    codes = np.load(DATA / "latents.npy", mmap_mode="r")
    samplers = [
        TensorSampler(torch.from_numpy(codes[ids]).to(device), replacement=False)
        for ids in (folds(full=True)[0] if train_ids is None else train_ids)
    ]
    if method == "VarEOT":
        g, xi = network().cuda(), network().cuda()
        ema = copy.deepcopy(g).requires_grad_(False)
        opt = torch.optim.AdamW(
            [*g.parameters(), *xi.parameters()],
            lr=vareot_lr,
            betas=(0.7, beta2),
            weight_decay=1e-4,
        )
        if final_lr is not None:
            decay = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=STEPS, eta_min=final_lr
            )
            clipped = torch.zeros((), device=device, dtype=torch.long)
            norms = []
        batch = 256
    else:
        m = mixture().double().cuda()
        m.init_r_by_samples(samplers[1].sample(10).double())
        log_m = torch.zeros((), device=device, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam(m.parameters(), lr=1.0)
        # At tau=16 the initial gradients reach 1e174. Keep Adam's
        # second moment finite by scaling its gradients and epsilon equally.
        mass_scale = 1e-64 if tau == 16 else 1.0
        mass_opt = torch.optim.Adam([log_m], lr=1e-3, eps=1e-8 * mass_scale)
        sched = torch.optim.lr_scheduler.MultiStepLR(
            opt, milestones=[500, 1000], gamma=0.1
        )
        batch = 256
    start = time.monotonic()
    with (log_dir / f"training_{method}_s{seed}.jsonl").open("w") as file:
        for i in range(1, STEPS + 1):
            x, y = [sampler.sample(batch) for sampler in samplers]
            opt.zero_grad(set_to_none=True)
            if method == "VarEOT":
                a = xi(x)
                noise = torch.randn((batch, 256, 512), device=device)
                logits = g(x[:, None] + math.sqrt(EPS) * noise).squeeze(-1) / EPS - a
                loss = (
                    EPS * (a.mean() + logits.double().clamp(max=30).exp().mean())
                    - g(y).mean()
                )
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    g.parameters(), clip_norm, error_if_nonfinite=True
                )
                xi_norm = torch.nn.utils.clip_grad_norm_(
                    xi.parameters(), clip_norm, error_if_nonfinite=True
                )
                opt.step()
                if final_lr is not None:
                    decay.step()
                    clipped.add_((logits.detach() > 30).sum())
                    norms.append(torch.stack((norm.detach(), xi_norm.detach())))
                with torch.no_grad():
                    torch._foreach_lerp_(
                        list(ema.parameters()), list(g.parameters()), 0.001
                    )
            else:
                x, y = x.double(), y.double()
                phi, psi = light_terms(m, log_m, x, y)
                if i == 1:
                    torch.testing.assert_close(
                        phi,
                        EPS * (m.get_marginal(x) + log_m - m.get_C(x))
                        + 0.5 * x.square().sum(-1),
                    )
                    torch.testing.assert_close(
                        psi, EPS * m.get_potential(y) + 0.5 * y.square().sum(-1)
                    )
                loss = EPS * log_m.exp() + tau * (
                    torch.expm1(-phi / tau).mean() + torch.expm1(-psi / tau).mean()
                )
                mass_opt.zero_grad(set_to_none=True)
                loss.backward()
                if tau == 16:
                    log_m.grad.mul_(mass_scale)
                    # Compute the same L2 clipping coefficient without squaring
                    # the original enormous values in the norm reduction.
                    grads = [p.grad for p in m.parameters() if p.grad is not None]
                    scale = (
                        torch.stack([g.abs().max() for g in grads]).max().clamp_min(1)
                    )
                    torch._foreach_div_(grads, scale)
                    norm = (
                        torch.linalg.vector_norm(
                            torch.stack(torch._foreach_norm(grads))
                        )
                        * scale
                    )
                    torch._foreach_mul_(
                        grads, scale * (1e5 / (norm + 1e-6)).clamp(max=1)
                    )
                else:
                    norm = torch.nn.utils.clip_grad_norm_(
                        m.parameters(), 1e5, error_if_nonfinite=True
                    )
                opt.step()
                mass_opt.step()
                sched.step()
            if i == 1 or i % 250 == 0:
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise FloatingPointError((method, seed, i))
                row = {
                    "step": i,
                    "loss": loss_value,
                    "gradient": norm.item(),
                    "elapsed_s": time.monotonic() - start,
                }
                if method == "VarEOT":
                    row["exp_clip_fraction"] = (logits > 30).float().mean().item()
                    if final_lr is not None:
                        block = torch.stack(norms)
                        row.update(
                            lr=opt.param_groups[0]["lr"],
                            clipped=clipped.item(),
                            max_gradient=block.max().item(),
                            potential_clips=int((block[:, 0] > clip_norm).sum()),
                            normalizer_clips=int((block[:, 1] > clip_norm).sum()),
                        )
                        norms.clear()
                        clipped.zero_()
                        if i in (16000, 18000):
                            torch.save(ema.state_dict(), log_dir / f"ema_{i}.pt")
                else:
                    row["log_mass"] = log_m.item()
                print(json.dumps(row), file=file, flush=True)
                if i == 1 or i % 2000 == 0:
                    print(method, seed, row, flush=True)
    state = {
        "method": method,
        "seed": seed,
        "steps": STEPS,
        "eps": EPS,
        "elapsed_s": time.monotonic() - start,
        "batch_size": batch,
        "device": torch.cuda.get_device_name(),
        "examples_per_domain": batch * STEPS,
    }
    if method == "VarEOT":
        state.update(
            potential=ema.state_dict(),
            normalizer=xi.state_dict(),
            lr=vareot_lr,
            final_lr=final_lr,
            clip_norm=clip_norm,
            beta2=beta2,
        )
    else:
        state.update(model=m.state_dict(), log_mass=log_m.detach(), tau=tau)
    tmp = dst.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=METHODS)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        fit(args.method, seed)
