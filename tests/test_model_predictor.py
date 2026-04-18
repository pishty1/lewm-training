from __future__ import annotations

import unittest

import torch
from torch import nn

from model import PredictorConfig, ViTSmallPredictor, build_vit_small_predictor
from model.predictor import AdaLayerNormZero


class PredictorTests(unittest.TestCase):
    def test_predictor_uses_vit_small_defaults(self):
        config = PredictorConfig()

        self.assertEqual(config.num_layers, 6)
        self.assertEqual(config.num_heads, 16)
        self.assertEqual(config.hidden_dim, 384)
        self.assertEqual(config.dropout, 0.1)
        self.assertEqual(config.attention_dropout_value, 0.1)
        self.assertEqual(config.action_input_dim, 25)

    def test_predictor_preserves_sequence_shape(self):
        predictor = build_vit_small_predictor()
        predictor.eval()

        tokens = torch.zeros(2, 4, 192)
        actions = torch.zeros(2, 4, 5, 5)
        with torch.no_grad():
            predicted = predictor(tokens, actions)

        self.assertEqual(tuple(predicted.shape), (2, 4, 192))

    def test_predictor_contains_dropout_and_layernorm(self):
        predictor = ViTSmallPredictor()

        dropouts = [module for module in predictor.modules() if isinstance(module, nn.Dropout)]
        self.assertTrue(dropouts)
        self.assertTrue(all(abs(module.p - 0.1) < 1e-8 for module in dropouts))
        self.assertTrue(any(isinstance(module, nn.LayerNorm) for module in predictor.modules()))

    def test_adaln_modulation_weights_start_at_zero(self):
        predictor = ViTSmallPredictor()

        ada_layers = [module for module in predictor.modules() if isinstance(module, AdaLayerNormZero)]
        self.assertEqual(len(ada_layers), predictor.config.num_layers * 2)
        for layer in ada_layers:
            self.assertTrue(torch.count_nonzero(layer.modulation.weight) == 0)
            self.assertTrue(torch.count_nonzero(layer.modulation.bias) == 0)

    def test_causal_attention_mask_blocks_future_positions(self):
        predictor = ViTSmallPredictor()

        mask = predictor.build_causal_attention_mask(
            4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        self.assertEqual(tuple(mask.shape), (4, 4))
        self.assertEqual(mask[0, 0].item(), 0.0)
        self.assertTrue(torch.isneginf(mask[0, 1]))
        self.assertTrue(torch.isneginf(mask[0, 3]))
        self.assertEqual(mask[3, 0].item(), 0.0)

    def test_predictor_does_not_look_at_future_tokens(self):
        predictor = build_vit_small_predictor()
        predictor.eval()

        actions = torch.zeros(1, 4, 5, 5)
        past_and_present = torch.zeros(1, 4, 192)
        future_perturbed = past_and_present.clone()
        future_perturbed[:, 2:] = 10.0

        with torch.no_grad():
            output_a = predictor(past_and_present, actions)
            output_b = predictor(future_perturbed, actions)

        self.assertTrue(torch.allclose(output_a[:, 0], output_b[:, 0], atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()