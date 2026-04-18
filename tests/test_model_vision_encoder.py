from __future__ import annotations

import unittest

import torch

from model.vision_encoder import VisionEncoderConfig, build_vit_tiny_encoder


class VisionEncoderTests(unittest.TestCase):
    def test_vit_tiny_encoder_produces_expected_shapes(self):
        model = build_vit_tiny_encoder()
        model.eval()

        images = torch.zeros(2, 3, 224, 224)
        with torch.no_grad():
            pooled = model(images)
            tokens = model(images, return_tokens=True)

        self.assertEqual(tuple(pooled.shape), (2, 192))
        self.assertEqual(tuple(tokens.shape), (2, 257, 192))

    def test_config_matches_roadmap_defaults(self):
        config = VisionEncoderConfig()

        self.assertEqual(config.patch_size, 14)
        self.assertEqual(config.num_layers, 12)
        self.assertEqual(config.num_heads, 3)
        self.assertEqual(config.hidden_dim, 192)
        self.assertEqual(config.mlp_dim, 768)


if __name__ == "__main__":
    unittest.main()