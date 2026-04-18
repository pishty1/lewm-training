from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class SIGRegConfig:
    num_directions: int = 1024
    quadrature_points: int = 64
    t_min: float = 0.2
    t_max: float = 4.0
    lambda_value: float = 1.0
    epsilon: float = 1e-8


class SIGReg(nn.Module):
    """Sketched-Isotropic-Gaussian Regularizer.

    This implementation follows Appendix A of the paper by sampling random unit
    directions, projecting embeddings into 1D, and minimizing the averaged
    univariate Epps-Pulley statistic against a standard normal target.
    """

    def __init__(self, config: SIGRegConfig | None = None):
        super().__init__()
        self.config = config or SIGRegConfig()

    def sample_unit_directions(
        self,
        embedding_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if embedding_dim <= 0:
            raise ValueError("`embedding_dim` must be positive.")

        directions = torch.randn(
            self.config.num_directions,
            embedding_dim,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        norms = directions.norm(dim=-1, keepdim=True).clamp_min(self.config.epsilon)
        return directions / norms

    def build_quadrature_nodes(self, *, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        if self.config.quadrature_points < 2:
            raise ValueError("`quadrature_points` must be at least 2.")

        nodes = torch.linspace(
            self.config.t_min,
            self.config.t_max,
            self.config.quadrature_points,
            device=device,
            dtype=dtype,
        )
        spacing = (self.config.t_max - self.config.t_min) / (self.config.quadrature_points - 1)
        weights = torch.full_like(nodes, spacing)
        weights[0] *= 0.5
        weights[-1] *= 0.5
        return nodes, weights

    def project_embeddings(self, embeddings: Tensor, directions: Tensor) -> Tensor:
        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected embeddings with shape [batch, features], got {embeddings.shape}."
            )
        if directions.ndim != 2:
            raise ValueError(
                f"Expected directions with shape [num_directions, features], got {directions.shape}."
            )
        if embeddings.shape[-1] != directions.shape[-1]:
            raise ValueError(
                f"Embedding dim {embeddings.shape[-1]} does not match direction dim {directions.shape[-1]}."
            )

        return embeddings @ directions.transpose(0, 1)

    def epps_pulley_statistic(self, projections: Tensor) -> Tensor:
        if projections.ndim != 2:
            raise ValueError(
                f"Expected projections with shape [batch, num_directions], got {projections.shape}."
            )

        nodes, weights = self.build_quadrature_nodes(device=projections.device, dtype=projections.dtype)
        gaussian_cf = torch.exp(-0.5 * nodes.square())
        window = torch.exp(-0.5 * nodes.square() / (self.config.lambda_value**2))

        phases = projections.unsqueeze(-1) * nodes
        ecf_real = torch.cos(phases).mean(dim=0)
        ecf_imag = torch.sin(phases).mean(dim=0)

        diff_real = ecf_real - gaussian_cf
        diff_sq = diff_real.square() + ecf_imag.square()
        integral = (weights * window * diff_sq).sum(dim=-1)
        return integral

    def forward(self, embeddings: Tensor, *, generator: torch.Generator | None = None) -> Tensor:
        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected embeddings with shape [batch, features], got {embeddings.shape}."
            )

        directions = self.sample_unit_directions(
            embeddings.shape[-1],
            device=embeddings.device,
            dtype=embeddings.dtype,
            generator=generator,
        )
        projections = self.project_embeddings(embeddings, directions)
        return self.epps_pulley_statistic(projections).mean()


def build_sigreg_loss(
    num_directions: int = 1024,
    quadrature_points: int = 64,
    t_min: float = 0.2,
    t_max: float = 4.0,
    lambda_value: float = 1.0,
) -> SIGReg:
    return SIGReg(
        SIGRegConfig(
            num_directions=num_directions,
            quadrature_points=quadrature_points,
            t_min=t_min,
            t_max=t_max,
            lambda_value=lambda_value,
        )
    )