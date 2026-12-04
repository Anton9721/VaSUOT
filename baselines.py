"""Adapters for the official 2D VarEOT and KL U-LightOT notebooks."""
import torch

from third_party.vareot.solver import EOTConfig, EOTTrainer, MLP


def make_vareot(source, target, eps, *, device="cpu", dim=2, seed=42,
                steps=5000, batch=256, k=256, width=256):
    """Swiss-roll notebook settings, with caller-supplied data and epsilon."""
    torch.manual_seed(seed)
    cfg = EOTConfig(eps=lambda step: eps, batch_size=batch, device=device, K=k,
                    epoch=steps, lmc_steps=1000, lmc_step_size=0.001, seed=seed,
                    ema_momentum=0.999, max_diff_exp_clip=20, grad_clip=1.)
    trainer = EOTTrainer(cfg, source, target, MLP(dim, width).to(device),
                         MLP(dim, width).to(device), "VarEOT")
    trainer.opt_both = torch.optim.AdamW(
        list(trainer.f_phi.parameters()) + list(trainer.f_theta.parameters()),
        lr=3e-4, weight_decay=1e-4, betas=(0.7, 0.8))
    return trainer


class ULightOTBaseline:
    """KL training from ULightOT_gaussians.ipynb at 16be317eef00431dd6c118ab5511940199fd5010.

    Train for 20000 updates as in the notebook. model(x) draws conditional
    outputs. model.sample_marginal(n) draws the normalized learned source
    marginal. The total plan mass is exp(log_m).
    """
    def __init__(self, source, target, eps, tau, *, device="cpu", dim=2, seed=42):
        from third_party.light.ulight_ot import ULightOT

        torch.manual_seed(seed)
        self.model = ULightOT(dim=dim, k_potentials=10, l_potentials=10,
                              epsilon=float(eps), sampling_batch_size=128,
                              is_diagonal=True).to(device)
        self.source, self.target = source, target
        self.eps, self.tau, self.device = eps, tau, device
        self.log_m = torch.zeros(1, device=device, requires_grad=True)
        self.model.init_r_by_samples(target.sample(10))
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.mass_optimizer = torch.optim.Adam([self.log_m], lr=1e-3)
        self.step = 0

    def train_step(self):
        tau = 1000 if self.step < 2000 else self.tau
        self.optimizer.zero_grad()
        self.mass_optimizer.zero_grad()
        x = self.source.sample(128).to(self.device)
        y = self.target.sample(128).to(self.device)
        psi = self.eps * self.model.get_potential(y) + torch.norm(y, p=2, dim=-1)**2 / 2
        log_c = self.model.get_C(x)
        log_u = self.model.get_marginal(x)
        phi = self.eps * (log_u + self.log_m - log_c) + torch.norm(x, p=2, dim=-1)**2 / 2
        loss = (self.eps * self.log_m.exp() + (tau * (torch.exp(-phi / tau) - 1)).mean()
                + (tau * (torch.exp(-psi / tau) - 1)).mean())
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f"U-LightOT loss diverged at step {self.step}, tau={tau}")
        loss.backward()
        self.optimizer.step()
        self.mass_optimizer.step()
        self.step += 1
        return loss.detach()
