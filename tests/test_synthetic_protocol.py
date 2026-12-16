"""Regression checks for new Gaussian and spiral benchmark definitions."""

import unittest

import numpy as np
import torch

from experiments.gaussian_to_swiss_roll.synthetic_suite import OUT, SWISS, IMB, NOISE, HIGH, BOUNDARY, samplers
from experiments.gaussian_to_swiss_roll.synthetic_reference import GridPlan
from experiments.gaussian_to_swiss_roll.reference import Reference


class SyntheticProtocolTest(unittest.TestCase):
    def test_grid_certificate_at_optimum_and_after_constant_shift(self):
        from experiments.gaussian_to_swiss_roll.transport_optimality import Certificate
        for balanced in (False, True):
            audit = Certificate(OUT, 1, 1, NOISE, 20, balanced)
            values = np.zeros(len(audit.nodes))
            values[audit.keep] = audit.vstar if balanced else audit.gstar
            for shift in (0., .4):
                def potential(nodes):
                    return torch.from_numpy(values + shift)[:, None]
                result = audit.measure(potential)
                expected = 0 if balanced else np.expm1(shift) - shift
                self.assertAlmostEqual(result['dual_gap'], expected, places=8)
                self.assertLess(result['conditional_kl'], 1e-8)

    def test_observing_steps_preserves_ula_endpoint(self):
        from vasuot.inference import ULASampler
        sampler = ULASampler(eps=1, tau=1, step_size=.04, num_steps=9)
        x = torch.zeros(3, 2)
        potential = lambda y: y.square().sum(-1)
        states = {}
        def observe(step, current):
            states[step] = current.clone()
        def draw(callback):
            return sampler.sample_conditional(x, potential, num_samples=2,
                generator=torch.Generator().manual_seed(7), on_step=callback)
        torch.testing.assert_close(draw(None), draw(observe), rtol=0, atol=0)
        self.assertEqual(list(states), list(range(10)))
        torch.testing.assert_close(states[0], x[:, None].expand(-1, 2, -1))
        torch.testing.assert_close(states[9], draw(None), rtol=0, atol=0)

    def test_noise_shift_keeps_the_source_and_doubles_the_target_perturbation(self):
        def sample(noise):
            a, b = samplers(SWISS, noise, 811, "cpu")
            return a.sample(100), b.sample(100)

        x0, y0 = sample(0)
        x1, y1 = sample(NOISE)
        x2, y2 = sample(HIGH)
        torch.testing.assert_close(x0, x1)
        torch.testing.assert_close(x1, x2)
        torch.testing.assert_close(y2 - y0, 2 * (y1 - y0))

    def test_ratio_head_has_finite_tail_gradient(self):
        from experiments.gaussian_to_swiss_roll.synthetic_suite import potential_model, Run

        model = potential_model(Run(g_width=8))
        head = model.network[-1]
        with torch.no_grad():
            head.weight.zero_()
            head.bias.fill_(1000.0)
        ratio = model(torch.zeros(1, 2)).exp().sum()
        ratio.backward()
        expected = 1000.0 + np.hypot(1000.0, 1.0)
        self.assertAlmostEqual(ratio.item(), expected, places=2)
        self.assertAlmostEqual(
            head.bias.grad.item(), 1.0 + 1000.0 / np.hypot(1000.0, 1.0), places=5
        )

    def test_mh_chain_gaussian_conditional(self):
        from experiments.gaussian_to_swiss_roll.mcmc_baseline import ConditionalChain

        # A quadratic potential gives a Gaussian conditional with known moments.
        chain = ConditionalChain(lambda y: 0.5 * y.square().sum(-1, keepdim=True), 1.0, 1.0)
        rng = torch.Generator().manual_seed(71)
        x = torch.tensor([[1.0, -1.0]]).repeat(10000, 1)
        n = chain.global_steps + chain.local_steps
        y = chain.sample(
            x, torch.randn(n, len(x), 2, generator=rng), torch.rand(n, len(x), generator=rng).log()
        )
        torch.testing.assert_close(y.mean(0), x[0] / 2, atol=0.03, rtol=0)
        torch.testing.assert_close(y.var(0), torch.full((2,), 0.5), atol=0.03, rtol=0)

    def test_balanced_outlier_reference_matches_population_tail(self):
        from scipy.stats import norm

        prob = 0.95 * norm.sf(BOUNDARY / 0.35) + 0.05 * norm.sf((BOUNDARY - 3) / 0.35)
        grid = GridPlan(OUT, 1, 1, NOISE, 48, balanced=True)
        self.assertLess(grid.row_error, 1e-8)
        self.assertAlmostEqual(grid.outlier, prob, places=5)

    def test_dense_imbalance_reference_matches_product_reference(self):
        r = GridPlan(IMB, 1, 1, NOISE, 48)
        product = Reference(1, 1, cells=48, extent=4.5)
        pts = samplers(IMB, NOISE, 12345, "cpu")[0].sample(64).numpy()
        np.testing.assert_allclose(r.barycenter(pts), product.barycenter(pts), atol=1e-8)
        self.assertAlmostEqual(r.mass_left, product.mass_left, places=8)


if __name__ == "__main__":
    unittest.main()
