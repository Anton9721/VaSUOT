"""Numerical regressions for equations (30), (32), (34) and shared covariance."""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inference import ULASampler
from objectives import SemiUnbalancedVarEOTObjective
from samplers import GaussianMixtureSampler


class MethodTest(unittest.TestCase):
    def test_loss_and_both_gradients(self):
        rng = torch.Generator().manual_seed(3)
        x, y, z = [torch.randn(shape, generator=rng, dtype=torch.double)
                   for shape in [(3, 2), (4, 2), (3, 5, 2)]]
        a = torch.tensor([.1, -.3], dtype=torch.double, requires_grad=True)
        b = torch.tensor([.4, .2], dtype=torch.double, requires_grad=True)
        eps, tau = .7, 1.3
        impl = SemiUnbalancedVarEOTObjective(eps=eps,tau=tau,num_noise_samples=5)
        out = impl(x, y, lambda v: (v @ a).unsqueeze(-1),
                   lambda v: (v @ b).unsqueeze(-1), noise=z)
        partition = sum(torch.exp(-tau/eps * ((xi+math.sqrt(eps)*zi) @ a) - xi @ b)
                        for xi, block in zip(x,z) for zi in block) / 15
        expected = tau * sum(torch.exp(yi @ a) for yi in y)/4 + eps*((x@b).mean()+partition)
        torch.testing.assert_close(out.loss, expected)
        torch.testing.assert_close(out.dual_objective, tau+eps-eps*math.log(2*math.pi*eps)-expected)
        for actual, ref in zip(torch.autograd.grad(out.loss, (a,b)),
                               torch.autograd.grad(expected, (a,b))):
            torch.testing.assert_close(actual, ref)

    def test_ula_step(self):
        x = torch.tensor([[1.0, -0.5], [-0.2, .4]])
        eps, tau, eta = .7, 2.0, .03
        sampler = ULASampler(eps=eps,tau=tau,step_size=eta,num_steps=1)
        rng = torch.Generator().manual_seed(811)
        y = sampler.sample_conditional(x, lambda v: v.square().sum(-1,keepdim=True)/2,
                                       num_samples=3,generator=rng)
        initial = x[:,None,:].expand_as(y)
        z = torch.randn(y.shape,generator=rng.manual_seed(811))
        torch.testing.assert_close(y, initial-eta*tau/eps*initial+math.sqrt(2*eta)*z)

    def test_shared_covariance_matches_explicit_stack(self):
        means = torch.tensor([[-1.,0.],[1.,0.]])
        cov = torch.tensor([[.4,.1],[.1,.2]])
        def draw(c):
            return GaussianMixtureSampler(means,c,generator=torch.Generator().manual_seed(91)).sample(40)
        torch.testing.assert_close(draw(cov),draw(cov.repeat(2,1,1)))


if __name__ == "__main__":
    unittest.main()
