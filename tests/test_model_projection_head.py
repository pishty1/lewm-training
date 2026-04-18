from __future__ import annotations

import unittest

import torch
from torch import nn

from model import VisionEncoder, VisionEncoderWithProjectionHead, build_vit_tiny_encoder
from model.projection_head import ProjectionHead, ProjectionHeadConfig


class ProjectionHeadTests(unittest.TestCase):
    def test_projection_head_uses_linear_then_batchnorm(self):
        head = ProjectionHead(ProjectionHeadConfig(input_dim=192, output_dim=64))

        self.assertIsInstance(head.mlp, nn.Linear)
        self.assertIsInstance(head.batch_norm, nn.BatchNorm1d)
        self.assertFalse(any(isinstance(module, nn.LayerNorm) for module in head.modules()))

    def test_projection_head_maps_features_to_expected_shape(self):
        head = ProjectionHead(ProjectionHeadConfig(input_dim=192, output_dim=64))
        head.eval()

        features = torch.zeros(3, 192)
        with torch.no_grad():
            projected = head(features)

        self.assertEqual(tuple(projected.shape), (3, 64))

    def test_encoder_wrapper_extracts_cls_token_and_projects_it(self):
        encoder = build_vit_tiny_encoder()
        model = VisionEncoderWithProjectionHead(encoder=encoder)
        model.eval()

        images = torch.zeros(2, 3, 224, 224)
        with torch.no_grad():
            projected = model(images)

        self.assertEqual(tuple(projected.shape), (2, 192))
        self.assertIsInstance(model.encoder, VisionEncoder)


if __name__ == "__main__":
    unittest.main()