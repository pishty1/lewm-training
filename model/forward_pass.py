from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

from .predictor import ViTSmallPredictor, build_vit_small_predictor
from .projection_head import ProjectionHead, ProjectionHeadConfig
from .vision_encoder import VisionEncoder, build_vit_tiny_encoder


@dataclass(frozen=True)
class ForwardPassConfig:
    num_frames: int = 4
    context_frames: int = 3
    latent_dim: int = 192
    action_block_dim: int = 25


class LeWMForwardPass(nn.Module):
    """Encode four frames and predict the next three latent states."""

    def __init__(
        self,
        encoder: VisionEncoder | None = None,
        projection_head: ProjectionHead | None = None,
        predictor: ViTSmallPredictor | None = None,
        config: ForwardPassConfig | None = None,
    ):
        super().__init__()
        self.config = config or ForwardPassConfig()
        self.encoder = encoder or build_vit_tiny_encoder()

        encoder_output_dim = self.encoder.config.hidden_dim
        self.projection_head = projection_head or ProjectionHead(
            ProjectionHeadConfig(
                input_dim=encoder_output_dim,
                output_dim=self.config.latent_dim,
            )
        )
        self.predictor = predictor or build_vit_small_predictor(
            input_dim=self.config.latent_dim,
            action_input_dim=self.config.action_block_dim,
            output_dim=self.config.latent_dim,
            max_sequence_length=self.config.context_frames,
        )

    def _validate_frames(self, frames: Tensor) -> None:
        if frames.ndim != 5:
            raise ValueError(
                f"Expected frames with shape [batch, frames, channels, height, width], got {frames.shape}."
            )
        if frames.shape[1] != self.config.num_frames:
            raise ValueError(
                f"Expected {self.config.num_frames} frames, got {frames.shape[1]}."
            )

    def _validate_action_blocks(self, action_blocks: Tensor) -> None:
        if action_blocks.ndim < 3:
            raise ValueError(
                f"Expected action blocks with shape [batch, blocks, ...], got {action_blocks.shape}."
            )
        if action_blocks.shape[1] < self.config.context_frames:
            raise ValueError(
                f"Expected at least {self.config.context_frames} action blocks, got {action_blocks.shape[1]}."
            )

    def forward(self, frames: Tensor, action_blocks: Tensor) -> dict[str, Tensor]:
        self._validate_frames(frames)
        self._validate_action_blocks(action_blocks)

        batch_size, num_frames, channels, height, width = frames.shape
        flat_frames = frames.reshape(batch_size * num_frames, channels, height, width)
        encoded_frames = self.encoder(flat_frames)
        projected_frames = self.projection_head(encoded_frames)
        latents = projected_frames.reshape(batch_size, num_frames, -1)

        context_latents = latents[:, : self.config.context_frames]
        context_action_blocks = action_blocks[:, : self.config.context_frames]
        predictions = self.predictor(context_latents, context_action_blocks)

        return {
            "latents": latents,
            "context_latents": context_latents,
            "context_action_blocks": context_action_blocks,
            "predictions": predictions,
            "target_latents": latents[:, 1 : self.config.context_frames + 1],
        }


def build_lewm_forward_pass(
    encoder: VisionEncoder | None = None,
    projection_head: ProjectionHead | None = None,
    predictor: ViTSmallPredictor | None = None,
) -> LeWMForwardPass:
    return LeWMForwardPass(
        encoder=encoder,
        projection_head=projection_head,
        predictor=predictor,
    )