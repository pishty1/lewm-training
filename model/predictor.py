from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class PredictorConfig:
    input_dim: int = 192
    action_input_dim: int = 25
    hidden_dim: int = 384
    output_dim: int = 192
    num_layers: int = 6
    num_heads: int = 16
    dropout: float = 0.1
    attention_dropout: float | None = None
    mlp_ratio: float = 4.0
    layer_norm_eps: float = 1e-6
    max_sequence_length: int = 16

    @property
    def mlp_dim(self) -> int:
        return int(self.hidden_dim * self.mlp_ratio)

    @property
    def attention_dropout_value(self) -> float:
        return self.dropout if self.attention_dropout is None else self.attention_dropout


class AdaLayerNormZero(nn.Module):
    def __init__(self, hidden_dim: int, condition_dim: int, eps: float = 1e-6):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim
        self.norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.modulation = nn.Linear(condition_dim, hidden_dim * 2)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, inputs: Tensor, condition: Tensor) -> Tensor:
        if inputs.shape != condition.shape:
            raise ValueError(
                f"AdaLN requires matching input and condition shapes, got {inputs.shape} and {condition.shape}."
            )

        shift, scale = self.modulation(condition).chunk(2, dim=-1)
        normalized = self.norm(inputs)
        return normalized * (1.0 + scale) + shift


class PredictorBlock(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        self.ada_norm1 = AdaLayerNormZero(
            hidden_dim=config.hidden_dim,
            condition_dim=config.hidden_dim,
            eps=config.layer_norm_eps,
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.num_heads,
            dropout=config.attention_dropout_value,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(config.dropout)
        self.ada_norm2 = AdaLayerNormZero(
            hidden_dim=config.hidden_dim,
            condition_dim=config.hidden_dim,
            eps=config.layer_norm_eps,
        )
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_dim, config.mlp_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.mlp_dim, config.hidden_dim),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        inputs: Tensor,
        action_condition: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        residual = inputs
        x = self.ada_norm1(inputs, action_condition)
        x, _ = self.attention(x, x, x, attn_mask=attention_mask, need_weights=False)
        x = self.dropout1(x)
        x = residual + x

        residual = x
        x = self.ada_norm2(x, action_condition)
        x = self.mlp(x)
        return residual + x


class ViTSmallPredictor(nn.Module):
    """ViT-Small style latent predictor for sequence-to-sequence modeling."""

    def __init__(self, config: PredictorConfig | None = None):
        super().__init__()
        self.config = config or PredictorConfig()
        self.input_projection = nn.Linear(self.config.input_dim, self.config.hidden_dim)
        self.action_projection = nn.Linear(self.config.action_input_dim, self.config.hidden_dim)
        self.positional_embedding = nn.Parameter(
            torch.zeros(1, self.config.max_sequence_length, self.config.hidden_dim)
        )
        self.positional_dropout = nn.Dropout(self.config.dropout)
        self.blocks = nn.ModuleList(
            [PredictorBlock(self.config) for _ in range(self.config.num_layers)]
        )
        self.norm = nn.LayerNorm(self.config.hidden_dim, eps=self.config.layer_norm_eps)
        self.output_projection = nn.Linear(self.config.hidden_dim, self.config.output_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.positional_embedding, std=0.02)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        for block in self.blocks:
            block.ada_norm1.reset_parameters()
            block.ada_norm2.reset_parameters()

    def build_causal_attention_mask(
        self,
        sequence_length: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        mask = torch.full(
            (sequence_length, sequence_length),
            float("-inf"),
            device=device,
            dtype=dtype,
        )
        return torch.triu(mask, diagonal=1)

    def _prepare_action_condition(self, actions: Tensor, sequence_length: int) -> Tensor:
        if actions.ndim < 3:
            raise ValueError(
                f"Expected actions with shape [batch, sequence, ...], got {actions.shape}."
            )
        if actions.shape[1] != sequence_length:
            raise ValueError(
                f"Action sequence length {actions.shape[1]} does not match token sequence length {sequence_length}."
            )

        flattened_actions = actions.reshape(actions.shape[0], actions.shape[1], -1)
        action_feature_dim = flattened_actions.shape[-1]
        if action_feature_dim != self.config.action_input_dim:
            raise ValueError(
                f"Expected flattened action dim {self.config.action_input_dim}, got {action_feature_dim}."
            )

        return self.action_projection(flattened_actions)

    def forward(self, inputs: Tensor, actions: Tensor) -> Tensor:
        if inputs.ndim != 3:
            raise ValueError(
                f"Expected a 3D tensor [batch, sequence, features], got {inputs.shape}."
            )

        _, sequence_length, feature_dim = inputs.shape
        if feature_dim != self.config.input_dim:
            raise ValueError(
                f"Expected input dim {self.config.input_dim}, got {feature_dim}."
            )
        if sequence_length > self.config.max_sequence_length:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds max_sequence_length={self.config.max_sequence_length}."
            )

        x = self.input_projection(inputs)
        action_condition = self._prepare_action_condition(actions, sequence_length)
        x = x + self.positional_embedding[:, :sequence_length]
        x = self.positional_dropout(x)
        attention_mask = self.build_causal_attention_mask(
            sequence_length,
            device=x.device,
            dtype=x.dtype,
        )

        for block in self.blocks:
            x = block(x, action_condition, attention_mask=attention_mask)

        x = self.norm(x)
        return self.output_projection(x)


def build_vit_small_predictor(
    input_dim: int = 192,
    action_input_dim: int = 25,
    output_dim: int = 192,
    max_sequence_length: int = 16,
) -> ViTSmallPredictor:
    return ViTSmallPredictor(
        PredictorConfig(
            input_dim=input_dim,
            action_input_dim=action_input_dim,
            output_dim=output_dim,
            max_sequence_length=max_sequence_length,
        )
    )