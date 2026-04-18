from __future__ import annotations

import unittest

import torch
from torch import nn

from model.forward_pass import ForwardPassConfig, LeWMForwardPass


class RecordingEncoder(nn.Module):
    def __init__(self, output_dim: int = 8):
        super().__init__()
        self.config = type("Config", (), {"hidden_dim": output_dim})()
        self.seen_shape: tuple[int, ...] | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.seen_shape = tuple(inputs.shape)
        batch_size = inputs.shape[0]
        return torch.arange(batch_size * self.config.hidden_dim, dtype=inputs.dtype).reshape(
            batch_size, self.config.hidden_dim
        )


class IdentityProjectionHead(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs


class RecordingPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_inputs_shape: tuple[int, ...] | None = None
        self.seen_actions_shape: tuple[int, ...] | None = None

    def forward(self, inputs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        self.seen_inputs_shape = tuple(inputs.shape)
        self.seen_actions_shape = tuple(actions.shape)
        return inputs + 1.0


class ForwardPassTests(unittest.TestCase):
    def test_forward_pass_uses_four_frames_and_first_three_action_blocks(self):
        encoder = RecordingEncoder(output_dim=8)
        projection_head = IdentityProjectionHead()
        predictor = RecordingPredictor()
        model = LeWMForwardPass(
            encoder=encoder,
            projection_head=projection_head,
            predictor=predictor,
            config=ForwardPassConfig(latent_dim=8, action_block_dim=25),
        )

        frames = torch.zeros(2, 4, 3, 8, 8)
        action_blocks = torch.zeros(2, 4, 5, 5)

        outputs = model(frames, action_blocks)

        self.assertEqual(encoder.seen_shape, (8, 3, 8, 8))
        self.assertEqual(predictor.seen_inputs_shape, (2, 3, 8))
        self.assertEqual(predictor.seen_actions_shape, (2, 3, 5, 5))
        self.assertEqual(tuple(outputs["latents"].shape), (2, 4, 8))
        self.assertEqual(tuple(outputs["context_latents"].shape), (2, 3, 8))
        self.assertEqual(tuple(outputs["predictions"].shape), (2, 3, 8))
        self.assertEqual(tuple(outputs["target_latents"].shape), (2, 3, 8))

    def test_forward_pass_rejects_wrong_number_of_frames(self):
        model = LeWMForwardPass(
            encoder=RecordingEncoder(output_dim=8),
            projection_head=IdentityProjectionHead(),
            predictor=RecordingPredictor(),
            config=ForwardPassConfig(latent_dim=8),
        )

        with self.assertRaises(ValueError):
            model(torch.zeros(1, 3, 3, 8, 8), torch.zeros(1, 4, 5, 5))


if __name__ == "__main__":
    unittest.main()