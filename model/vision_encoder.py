from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class VisionEncoderConfig:
    image_size: int = 224
    patch_size: int = 14
    in_channels: int = 3
    hidden_dim: int = 192
    num_layers: int = 12
    num_heads: int = 3
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6

    @property
    def mlp_dim(self) -> int:
        return int(self.hidden_dim * self.mlp_ratio)

    @property
    def grid_size(self) -> int:
        if self.image_size % self.patch_size != 0:
            raise ValueError("`image_size` must be divisible by `patch_size`.")
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        grid_size = self.grid_size
        return grid_size * grid_size


class PatchEmbedding(nn.Module):
    def __init__(self, config: VisionEncoderConfig):
        super().__init__()
        self.projection = nn.Conv2d(
            config.in_channels,
            config.hidden_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 4:
            raise ValueError(
                f"Expected a 4D tensor [batch, channels, height, width], got {inputs.shape}."
            )
        return self.projection(inputs).flatten(2).transpose(1, 2)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, config: VisionEncoderConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_dim, eps=config.layer_norm_eps)
        self.attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.num_heads,
            dropout=config.attention_dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(config.dropout)
        self.norm2 = nn.LayerNorm(config.hidden_dim, eps=config.layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_dim, config.mlp_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.mlp_dim, config.hidden_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        residual = inputs
        x = self.norm1(inputs)
        x, _ = self.attention(x, x, x, need_weights=False)
        x = self.dropout1(x)
        x = residual + x

        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        return residual + x


class VisionEncoder(nn.Module):
    """ViT-Tiny style encoder that returns a CLS token or all tokens."""

    def __init__(self, config: VisionEncoderConfig | None = None):
        super().__init__()
        self.config = config or VisionEncoderConfig()
        self.patch_embedding = PatchEmbedding(self.config)
        self.class_token = nn.Parameter(torch.zeros(1, 1, self.config.hidden_dim))
        self.positional_embedding = nn.Parameter(
            torch.zeros(1, self.config.num_patches + 1, self.config.hidden_dim)
        )
        self.positional_dropout = nn.Dropout(self.config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(self.config) for _ in range(self.config.num_layers)]
        )
        self.norm = nn.LayerNorm(self.config.hidden_dim, eps=self.config.layer_norm_eps)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.positional_embedding, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward_features(self, inputs: Tensor) -> Tensor:
        patches = self.patch_embedding(inputs)
        batch_size = patches.shape[0]
        class_token = self.class_token.expand(batch_size, -1, -1)
        tokens = torch.cat([class_token, patches], dim=1)
        tokens = tokens + self.positional_embedding[:, : tokens.shape[1]]
        tokens = self.positional_dropout(tokens)

        for block in self.blocks:
            tokens = block(tokens)

        return self.norm(tokens)

    def forward(self, inputs: Tensor, return_tokens: bool = False) -> Tensor:
        encoded_tokens = self.forward_features(inputs)
        return encoded_tokens if return_tokens else encoded_tokens[:, 0]


def build_vit_tiny_encoder(config: VisionEncoderConfig | None = None) -> VisionEncoder:
    """Build a ViT-Tiny encoder with patch size 14, 12 layers, 3 heads, and 192 hidden dim."""

    return VisionEncoder(config=config or VisionEncoderConfig())


ViTTinyEncoder = VisionEncoder
