"""Finite-grid objective certificates and longer independent optimizer replays."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

from experiments.gaussian_to_swiss_roll.transport_validation import METHODS, dest, grid, load, split, task_event
from experiments.gaussian_to_swiss_roll.synthetic_suite import BAL, SEEDS, SU, NOISE, OUT, SWISS, Run, jobs, train_long
from experiments.gaussian_to_swiss_roll.synthetic_reference import EXTENT, GridPlan, densities


class Certificate:
    """Primal/dual identities for the exact discrete problem used by POT."""

    def __init__(self, task, eps, tau, noise, n, balanced):
        self.eps, self.tau, self.balanced = eps, tau, balanced
        self.task = task
        ref = GridPlan(task, eps, tau, noise, n, balanced)
        self.nodes = grid(n, EXTENT)
        a, b = densities(task, self.nodes, noise)
        kx = a > a.max() * 1e-35
        self.keep = b > b.max() * 1e-100
        np.testing.assert_array_equal(self.nodes[self.keep], ref.support)
        self.a = a[kx] / a[kx].sum()
        self.b = b[self.keep] / b[self.keep].sum()
        self.x = self.nodes[kx]
        self.vstar = ref.log_v
        self.mstar = np.zeros_like(self.b)
        self.logz = np.zeros_like(self.a)
        for sl, cost in self.blocks():
            logits = self.vstar - cost[:, self.keep] / eps
            z = logsumexp(logits, axis=1)
            self.logz[sl] = z
            self.mstar += self.a[sl] @ np.exp(logits - z[:, None])
        self.gstar = np.log(self.mstar / self.b)
        if not balanced:
            # The target scaling is fixed up to a row-normalization constant.
            shift = self.vstar + tau * self.gstar / eps
            assert np.ptp(shift) < 1e-7
        else:
            assert abs(self.mstar - self.b).sum() < 1e-8

    def blocks(self):
        for start in range(0, len(self.x), 128):
            sl = slice(start, start + 128)
            yield sl, cdist(self.x[sl], self.nodes, "sqeuclidean") * 0.5

    def measure(self, net):
        g = net(torch.from_numpy(self.nodes).float()).flatten().double().numpy()
        v = g / self.eps if self.balanced else -self.tau * g / self.eps
        marginal = np.zeros_like(self.b)
        zdelta = omitted = cross = mean_square = 0.0
        for sl, cost in self.blocks():
            logits = v - cost / self.eps
            support = logits[:, self.keep]
            z = logsumexp(support, axis=1)
            probs = np.exp(support - z[:, None])
            marginal += self.a[sl] @ probs
            mean = probs @ self.nodes[self.keep]
            cross += self.a[sl] @ (self.x[sl] * mean).sum(1)
            mean_square += self.a[sl] @ (mean**2).sum(1)
            zdelta += self.a[sl] @ (z - self.logz[sl])
            omitted += self.a[sl] @ (-np.expm1(z - logsumexp(logits, axis=1)))
        kl = self.mstar @ (self.vstar - v[self.keep]) + zdelta
        tv = abs(marginal - self.mstar).sum() / 2
        if self.balanced:
            terms = dict(
                dual_gap=self.eps * kl, primal_excess=np.nan, kkt_l1=abs(marginal - self.b).sum()
            )
        else:
            g = g[self.keep]
            exp_b = self.b * np.exp(g)
            # D* - D(g) splits into KL(q*||q) and the target exponential remainder.
            dual = self.eps * kl + self.tau * (exp_b.sum() - 1 - self.mstar @ (g - self.gstar))
            rev = marginal @ (v[self.keep] - self.vstar) - zdelta
            primal = self.eps * rev + self.tau * (marginal @ np.log(marginal / self.mstar))
            # Independent Fenchel gap identity for the same feasible learned plan.
            fenchel = self.tau * (marginal @ np.log(marginal / exp_b) - 1 + exp_b.sum())
            np.testing.assert_allclose(dual + primal, fenchel, atol=2e-8, rtol=1e-7)
            terms = dict(dual_gap=dual, primal_excess=primal, kkt_l1=abs(marginal - exp_b).sum())
        assert kl >= -1e-9 and terms["dual_gap"] >= -1e-8
        source_square = self.a @ (self.x**2).sum(1)
        target_square = marginal @ (self.nodes[self.keep] ** 2).sum(1)
        return dict(
            **terms,
            conditional_kl=kl,
            marginal_tv=tv,
            target_tv=abs(marginal - self.b).sum() / 2,
            omitted_probability=omitted,
            cost=0.5 * (source_square + target_square) - cross,
            vcond=target_square - mean_square,
            event_probability=marginal @ task_event(self.task, self.nodes[self.keep]).astype(float),
        )


def assess(task):
    p = dest(task)
    rows = []
    entries = jobs(task)
    for n in (48, 72):
        grouped = {}
        for r, noise in entries:
            main = r == Run(method=r.method, seed=r.seed) and noise == NOISE
            if n == 72 and not main:
                continue
            grouped.setdefault((r.eps, r.tau, noise, r.method == BAL), []).append((r, main))
        for (eps, tau, noise, balanced), group in grouped.items():
            cert = Certificate(task, eps, tau, noise, n, balanced)
            for r, main in group:
                for stage in ["early_potential", "potential"] if main else ["potential"]:
                    net, record = load(task, r, noise, stage)
                    rows.append(
                        dict(
                            key=r.key,
                            method=r.method,
                            seed=r.seed,
                            eps=eps,
                            tau=tau,
                            noise=noise,
                            main=main,
                            grid=n,
                            stage=stage,
                            step=record["steps"] if stage == "potential" else 2200,
                            **cert.measure(net),
                        )
                    )
    pd.DataFrame(rows).to_csv(p / "grid_optimality.csv", index=False)


def replay(task):
    rows = []
    for method in METHODS:
        r = Run(method=method, seed=42)
        saved, record = load(task, r)
        stop = record["steps"]
        cert = Certificate(task, 1, 1, NOISE, 48, method == BAL)

        def checkpoint(step, ema, raw, xi):
            if step not in {1, 500, 1000, 2200, 4000, stop, stop + 1000, stop + 3000}:
                return
            from copy import deepcopy

            net = deepcopy(ema).cpu().requires_grad_(False)
            metrics = cert.measure(net)
            if xi is not None:
                # The two current (non-EMA) nets occur jointly in the training loss.
                x, _ = split(task, 42, 16_000_000, 256)
                nodes = grid(120, 6.0)
                yt = torch.from_numpy(nodes).float().cuda()
                with torch.no_grad():
                    value = raw(yt).flatten().double().cpu().numpy()
                    predicted = xi(x.cuda()).flatten().double().cpu().numpy()
                logweight = value if method == BAL else -value
                log_z = logsumexp(logweight - 0.5 * cdist(x, nodes, "sqeuclidean"), axis=1)
                log_z += np.log(0.1**2 / (2 * np.pi))  # epsilon = 1, dimension = 2
                residual = predicted - log_z
                metrics.update(
                    xi_rmse=np.sqrt(np.mean(residual**2)),
                    xi_excess=np.mean(residual + np.expm1(-residual)),
                )
            delta = np.nan
            if step == stop:
                delta = max(
                    (u - v).abs().max().item() for u, v in zip(net.parameters(), saved.parameters())
                )
            rows.append(
                dict(
                    method=method,
                    seed=42,
                    step=step,
                    archived_stop=stop,
                    weight_max_diff_at_stop=delta,
                    **metrics,
                )
            )

        with tempfile.TemporaryDirectory() as working:
            train_long(
                task,
                r,
                NOISE,
                output_dir=Path(working),
                on_checkpoint=checkpoint,
                stop_at=stop + 3000,
            )
        print("replayed", task, method, flush=True)
    pd.DataFrame(rows).to_csv(dest(task) / "extended_trajectory.csv", index=False)


def noise_transfer():
    from experiments.gaussian_to_swiss_roll.synthetic_suite import HIGH, samplers
    from vasuot.metrics import energy_distance, wasserstein2_distance

    nodes = grid(120, 6.0)
    results = []
    for seed in SEEDS:
        x, _ = split(SWISS, seed, 17_000_000, 1024)
        cost = cdist(x, nodes, "sqeuclidean") * 0.5
        for method in (SU, BAL):
            r = Run(method=method, seed=seed)
            for trained in (NOISE, HIGH):
                net, _ = load(SWISS, r, trained)
                g = net(torch.from_numpy(nodes).float()).flatten().double().numpy()
                logits = (g if method == BAL else -g) - cost
                prob = np.exp(logits - logsumexp(logits, axis=1)[:, None])
                rng = np.random.default_rng(18_000_000 + seed)
                points = nodes[[rng.choice(len(row), p=row) for row in prob]]
                for tested in (NOISE, HIGH):
                    _, tgt = samplers(SWISS, tested, 17_000_000 + seed, "cpu")
                    y = tgt.sample(len(x))
                    results.append(
                        dict(
                            method=method,
                            seed=seed,
                            train_noise=trained / 7.5,
                            test_noise=tested / 7.5,
                            w2=wasserstein2_distance(points, y),
                            energy=energy_distance(points, y),
                        )
                    )
    pd.DataFrame(results).to_csv(dest(SWISS) / "stationary_noise_transfer.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["assess", "replay", "transfer"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "transfer":
        noise_transfer()
        raise SystemExit
    for task in (SWISS,):
        (assess if args.stage == "assess" else replay)(task)
