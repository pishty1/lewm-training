from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

from .vision_encoder import VisionEncoder


@dataclass(frozen=True)
class ProjectionHeadConfig:
    input_dim: int = 192
    output_dim: int = 192
    bias: bool = False
    batch_norm_eps: float = 1e-5
    momentum: float = 0.1


class ProjectionHead(nn.Module):
    """One-layer projection head with BatchNorm, as required by the roadmap."""

    def __init__(self, config: ProjectionHeadConfig | None = None):
        super().__init__()
        self.config = config or ProjectionHeadConfig()
        self.mlp = nn.Linear(
            self.config.input_dim,
            self.config.output_dim,
            bias=self.config.bias,
        )
        self.batch_norm = nn.BatchNorm1d(
            self.config.output_dim,
            eps=self.config.batch_norm_eps,
            momentum=self.config.momentum,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.mlp.weight, std=0.02)
        if self.mlp.bias is not None:
            nn.init.zeros_(self.mlp.bias)
        nn.init.ones_(self.batch_norm.weight)
        nn.init.zeros_(self.batch_norm.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2:
            raise ValueError(f"Expected a 2D tensor [batch, features], got {inputs.shape}.")

        projected = self.mlp(inputs)
        return self.batch_norm(projected)


class VisionEncoderWithProjectionHead(nn.Module):
    """Extract the ViT CLS token and pass it through the BatchNorm projection head."""

    def __init__(
        self,
        encoder: VisionEncoder,
        projection_head: ProjectionHead | None = None,
    ):
        super().__init__()
        self.encoder = encoder
        self.projection_head = projection_head or ProjectionHead(
            ProjectionHeadConfig(input_dim=encoder.config.hidden_dim)
        )

    def forward(self, inputs: Tensor) -> Tensor:
        cls_token = self.encoder(inputs)
        return self.projection_head(cls_token)


def build_vit_tiny_projection_head(output_dim: int = 192) -> ProjectionHead:
    return ProjectionHead(ProjectionHeadConfig(output_dim=output_dim))