from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice
from typing import Iterable

import torch
from torch import Tensor, nn

from .forward_pass import LeWMForwardPass
from .sigreg import SIGReg, SIGRegConfig, build_sigreg_loss


@dataclass(frozen=True)
class LeWMTrainingConfig:
    epochs: int = 10
    learning_rate: float = 3e-4
    weight_decay: float = 0.05
    sigreg_weight: float = 0.1
    device: str | torch.device = "auto"
    mse_reduction: str = "mean"
    sigreg_config: SIGRegConfig = field(default_factory=SIGRegConfig)


def resolve_training_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LeWMTrainer:
    """Train the forward model with AdamW, MSE, and SIGReg."""

    def __init__(
        self,
        model: LeWMForwardPass,
        sigreg: SIGReg | None = None,
        config: LeWMTrainingConfig | None = None,
    ):
        self.model = model
        self.config = config or LeWMTrainingConfig()
        self.sigreg = sigreg or build_sigreg_loss(
            num_directions=self.config.sigreg_config.num_directions,
            quadrature_points=self.config.sigreg_config.quadrature_points,
            t_min=self.config.sigreg_config.t_min,
            t_max=self.config.sigreg_config.t_max,
            lambda_value=self.config.sigreg_config.lambda_value,
        )

        self.device = resolve_training_device(self.config.device)
        self.model.to(self.device)
        self.sigreg.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.criterion = nn.MSELoss(reduction=self.config.mse_reduction)

    def _move_batch_to_device(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return {key: value.to(self.device) if torch.is_tensor(value) else value for key, value in batch.items()}

    def training_step(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        batch = self._move_batch_to_device(batch)
        frames = batch["frames"]
        action_blocks = batch["action_blocks"]

        outputs = self.model(frames, action_blocks)
        predictions = outputs["predictions"]
        targets = outputs["target_latents"]
        latents = outputs["latents"]

        mse_loss = self.criterion(predictions, targets)
        sigreg_loss = self.sigreg(latents.reshape(-1, latents.shape[-1]))
        total_loss = mse_loss + self.config.sigreg_weight * sigreg_loss

        return {
            "loss": total_loss,
            "mse_loss": mse_loss,
            "sigreg_loss": sigreg_loss,
        }

    def fit(
        self,
        dataloader: Iterable[dict[str, Tensor]],
        epochs: int | None = None,
        max_batches: int | None = None,
    ) -> list[dict[str, float]]:
        total_epochs = epochs if epochs is not None else self.config.epochs
        history: list[dict[str, float]] = []

        self.model.train()
        for _ in range(total_epochs):
            epoch_loss = 0.0
            epoch_mse = 0.0
            epoch_sigreg = 0.0
            num_batches = 0

            batch_iterator = islice(dataloader, max_batches) if max_batches is not None else dataloader
            for batch in batch_iterator:
                self.optimizer.zero_grad(set_to_none=True)
                metrics = self.training_step(batch)
                metrics["loss"].backward()
                self.optimizer.step()

                epoch_loss += float(metrics["loss"].detach().item())
                epoch_mse += float(metrics["mse_loss"].detach().item())
                epoch_sigreg += float(metrics["sigreg_loss"].detach().item())
                num_batches += 1

            if num_batches == 0:
                raise ValueError("The dataloader produced no batches.")

            history.append(
                {
                    "loss": epoch_loss / num_batches,
                    "mse_loss": epoch_mse / num_batches,
                    "sigreg_loss": epoch_sigreg / num_batches,
                }
            )

        return history


def train_lewm_model(
    model: LeWMForwardPass,
    dataloader: Iterable[dict[str, Tensor]],
    config: LeWMTrainingConfig | None = None,
    max_batches: int | None = None,
) -> list[dict[str, float]]:
    trainer = LeWMTrainer(model=model, config=config)
    return trainer.fit(dataloader, max_batches=max_batches)