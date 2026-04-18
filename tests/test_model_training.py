from __future__ import annotations

import unittest

import torch
from torch import nn

from model.training import LeWMTrainer, LeWMTrainingConfig, train_lewm_model


class RecordingForwardPass(nn.Module):
    def __init__(self):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(0.0))

    def forward(self, frames: torch.Tensor, action_blocks: torch.Tensor) -> dict[str, torch.Tensor]:
        batch_size = frames.shape[0]
        latent = self.param + torch.ones(batch_size, 4, 8, device=frames.device)
        predictions = latent[:, :3]
        return {
            "latents": latent,
            "context_latents": latent[:, :3],
            "context_action_blocks": action_blocks[:, :3],
            "predictions": predictions,
            "target_latents": latent[:, 1:4].detach() * 0.0,
        }


class NoOpSIGReg(nn.Module):
    def forward(self, embeddings: torch.Tensor, *, generator=None) -> torch.Tensor:
        del generator
        return embeddings.sum() * 0.0


class TrainingTests(unittest.TestCase):
    def test_training_uses_adamw_and_combines_losses(self):
        model = RecordingForwardPass()
        trainer = LeWMTrainer(
            model=model,
            sigreg=NoOpSIGReg(),
            config=LeWMTrainingConfig(epochs=10, learning_rate=1e-3, weight_decay=0.1),
        )

        self.assertIsInstance(trainer.optimizer, torch.optim.AdamW)
        self.assertEqual(trainer.config.epochs, 10)

        batch = {
            "frames": torch.zeros(2, 4, 3, 8, 8),
            "action_blocks": torch.zeros(2, 4, 5, 5),
        }
        metrics = trainer.training_step(batch)
        metrics["loss"].backward()

        self.assertAlmostEqual(metrics["mse_loss"].item(), 1.0, places=5)
        self.assertAlmostEqual(metrics["sigreg_loss"].item(), 0.0, places=5)
        self.assertAlmostEqual(metrics["loss"].item(), 1.0, places=5)
        self.assertIsNotNone(model.param.grad)
        self.assertNotEqual(model.param.grad.item(), 0.0)

    def test_train_lewm_model_runs_for_ten_epochs_by_default(self):
        model = RecordingForwardPass()
        trainer = LeWMTrainer(
            model=model,
            sigreg=NoOpSIGReg(),
            config=LeWMTrainingConfig(epochs=10, learning_rate=1e-3, weight_decay=0.0),
        )
        dataloader = [
            {
                "frames": torch.zeros(2, 4, 3, 8, 8),
                "action_blocks": torch.zeros(2, 4, 5, 5),
            }
        ]

        history = trainer.fit(dataloader)

        self.assertEqual(len(history), 10)
        self.assertTrue(all("loss" in epoch for epoch in history))

    def test_train_helper_uses_configurable_trainer(self):
        model = RecordingForwardPass()
        dataloader = [
            {
                "frames": torch.zeros(1, 4, 3, 8, 8),
                "action_blocks": torch.zeros(1, 4, 5, 5),
            }
        ]

        history = train_lewm_model(
            model,
            dataloader,
            LeWMTrainingConfig(epochs=2, learning_rate=1e-3, weight_decay=0.0),
        )

        self.assertEqual(len(history), 2)

    def test_fit_accepts_max_batches_limit(self):
        model = RecordingForwardPass()
        trainer = LeWMTrainer(
            model=model,
            sigreg=NoOpSIGReg(),
            config=LeWMTrainingConfig(epochs=3, learning_rate=1e-3, weight_decay=0.0),
        )
        dataloader = [
            {
                "frames": torch.zeros(1, 4, 3, 8, 8),
                "action_blocks": torch.zeros(1, 4, 5, 5),
            },
            {
                "frames": torch.zeros(1, 4, 3, 8, 8),
                "action_blocks": torch.zeros(1, 4, 5, 5),
            },
        ]

        history = trainer.fit(dataloader, max_batches=1)

        self.assertEqual(len(history), 3)


if __name__ == "__main__":
    unittest.main()