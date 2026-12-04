"""Regression checks for report equations (32) and (34); run with unittest."""
import unittest

import torch

from src.inference import ULASampler
from src.objectives import SemiUnbalancedVarEOTObjective


class SUVarEOTEquations(unittest.TestCase):
    def test_loss_and_both_network_gradients(self):
        torch.manual_seed(7)
        x, y = torch.randn(3, 2).double(), torch.randn(4, 2).double()
        z = torch.randn(3, 5, 2).double()
        g, xi = (torch.nn.Linear(2, 1).double() for _ in range(2))
        eps, tau = 0.1, 1.
        params = list(g.parameters()) + list(xi.parameters())
        for clip in (None, 2.):
            def exponential(value):
                return (value if clip is None else value.clamp(max=clip)).exp()
            loss = SemiUnbalancedVarEOTObjective(
                eps=eps, tau=tau, num_noise_samples=5, exp_clip=clip
            )(x, y, g, xi, noise=z).loss
            target_term = torch.stack([exponential(g(point)) for point in y]).mean()
            partition = torch.stack([
                exponential(-tau * g(point + eps**0.5 * noise) / eps - xi(point))
                for point, noises in zip(x, z) for noise in noises
            ]).mean()
            expected = tau * target_term + eps * (xi(x).mean() + partition)
            torch.testing.assert_close(loss, expected)
            for actual, wanted in zip(torch.autograd.grad(loss, params), torch.autograd.grad(expected, params)):
                torch.testing.assert_close(actual, wanted)

    def test_one_langevin_update(self):
        x = torch.tensor([[1., 2.], [-1., 3.]])
        g = torch.nn.Linear(2, 1)
        eps, tau, eta = .1, 10., .001
        initial = x[:, None, :] + .2
        noise = torch.randn(initial.shape, generator=torch.Generator().manual_seed(7))
        expected = initial + eta / eps * (x[:, None, :] - initial - tau * g.weight) + (2*eta)**.5 * noise
        sampler = ULASampler(eps=eps, tau=tau, step_size=eta, num_steps=1)
        actual = sampler.sample_conditional(x, g, initial=initial, generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(actual, expected)
