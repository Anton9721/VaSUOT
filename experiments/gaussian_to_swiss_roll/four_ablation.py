"""Integrate the trained SU-VarEOT ablations and export optimization diagnostics."""

from itertools import groupby
import numpy as np
import pandas as pd
import torch

from experiments.gaussian_to_swiss_roll.synthetic_suite import SU, SWISS, NOISE, jobs, artifact_dir
from experiments.gaussian_to_swiss_roll.transport_validation import load, split
from experiments.gaussian_to_swiss_roll.transport_optimality import Certificate
from experiments.gaussian_to_swiss_roll.training import Run


@torch.no_grad()
def evaluate(task):
    p = artifact_dir(task) / "results" / "study"
    p.mkdir(parents=True, exist_ok=True)
    configs = [r for r, noise in jobs(task) if r.method == SU and noise == NOISE]
    rows = []
    for (eps, tau), group in groupby(
        sorted(configs, key=lambda r: (r.eps, r.tau)), key=lambda r: (r.eps, r.tau)
    ):
        cert = Certificate(task, eps, tau, NOISE, 48, False)
        for r in group:
            net, rec = load(task, r)
            late = pd.DataFrame(rec["history"])
            late = late[late.step >= rec["steps"] * 0.8]
            rows.append(
                dict(
                    key=r.key,
                    **rec["config"],
                    steps=rec["steps"],
                    stable=rec["stable"],
                    late_loss_sd=late.loss.std(),
                    late_grad_mean=late.gradient_norm.mean(),
                    fit_s=rec["solver_s"],
                    gpu_mib=rec["solver_gpu_mib"],
                    target_batch=rec.get("target_batch", 64),
                    **cert.measure(net),
                )
            )
    pd.DataFrame(rows).to_csv(p / "ablation.csv", index=False)


@torch.no_grad()
def proposal_error(task):
    """Nested Monte Carlo estimates of the partition expectation on one common fit."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, _ = load(task, Run())
    net = net.to(device)
    x, _ = split(task, 42, 30_000_000, 64)
    x = x.to(device)

    def integrand(points):
        blocks = [
            (-net(chunk)).double().exp().flatten()
            for chunk in points.reshape(-1, 2).split(4096)
        ]
        return torch.cat(blocks).reshape(points.shape[:-1])

    def normal_quadrature(order):
        nodes, weights = np.polynomial.hermite.hermgauss(order)
        axis = torch.from_numpy(nodes * np.sqrt(2)).float().to(device)
        z = torch.cartesian_prod(axis, axis)
        weights = torch.from_numpy(np.outer(weights, weights).ravel() / np.pi).to(
            device
        )
        return integrand(x[:, None, :] + z) @ weights

    coarse, fine = normal_quadrature(96), normal_quadrature(128)
    refinement = ((coarse / fine - 1).square().mean().sqrt()).item()
    rng = torch.Generator(device=device).manual_seed(31_000_042)
    z = torch.randn(64, 64, 256, 2, device=device, generator=rng)
    f = integrand(x[:, None, None, :] + z)
    rows = []
    for k in (32, 64, 128, 256):
        error = f[:, :, :k].mean(-1) / fine[:, None] - 1
        rows.append(
            dict(
                k=k,
                relative_rmse=error.square().mean().sqrt().item(),
                quadrature_relative_rms=refinement,
            )
        )
    pd.DataFrame(rows).to_csv(
        artifact_dir(task) / "results/study/proposal_error.csv", index=False
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate(SWISS)
    proposal_error(SWISS)
