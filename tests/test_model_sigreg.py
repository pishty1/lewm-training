from __future__ import annotations

import unittest

import torch

from model.sigreg import SIGReg, SIGRegConfig, build_sigreg_loss


class SIGRegTests(unittest.TestCase):
    def test_samples_unit_norm_directions(self):
        loss = SIGReg(SIGRegConfig(num_directions=32, quadrature_points=16))
        directions = loss.sample_unit_directions(
            12,
            device=torch.device("cpu"),
            dtype=torch.float32,
            generator=torch.Generator().manual_seed(123),
        )

        self.assertEqual(tuple(directions.shape), (32, 12))
        norms = directions.norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5))

    def test_gaussian_embeddings_have_lower_loss_than_collapsed_embeddings(self):
        loss = build_sigreg_loss(num_directions=128, quadrature_points=32)
        generator = torch.Generator().manual_seed(42)

        gaussian_embeddings = torch.randn(256, 16, generator=generator)
        collapsed_embeddings = torch.zeros(256, 16)

        gaussian_loss = loss(gaussian_embeddings, generator=torch.Generator().manual_seed(7))
        collapsed_loss = loss(collapsed_embeddings, generator=torch.Generator().manual_seed(7))

        self.assertGreater(collapsed_loss.item(), gaussian_loss.item())

    def test_project_embeddings_rejects_mismatched_dimensions(self):
        loss = SIGReg()
        embeddings = torch.zeros(4, 8)
        directions = torch.zeros(16, 7)

        with self.assertRaises(ValueError):
            loss.project_embeddings(embeddings, directions)

    def test_forward_returns_scalar_tensor(self):
        loss = build_sigreg_loss(num_directions=16, quadrature_points=8)
        embeddings = torch.randn(10, 6, generator=torch.Generator().manual_seed(11))

        value = loss(embeddings, generator=torch.Generator().manual_seed(99))

        self.assertEqual(value.ndim, 0)
        self.assertGreaterEqual(value.item(), 0.0)


if __name__ == "__main__":
    unittest.main()