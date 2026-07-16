from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


def _group_norm(channels: int, preferred_groups: int = 8) -> nn.GroupNorm:
    groups = min(preferred_groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class DnCNNStage(nn.Module):
    """17-layer DnCNN-style residual denoiser used for coarse denoising."""

    def __init__(self, in_channels: int = 1, features: int = 64, depth: int = 17):
        super().__init__()
        if depth < 3:
            raise ValueError("DnCNN depth must be at least 3.")

        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(depth - 2):
            layers.extend(
                [
                    nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(features),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.append(nn.Conv2d(features, in_channels, kernel_size=3, padding=1, bias=True))
        self.noise_predictor = nn.Sequential(*layers)

    def forward(self, noisy_high_b: torch.Tensor) -> torch.Tensor:
        predicted_noise = self.noise_predictor(noisy_high_b)
        return noisy_high_b - predicted_noise


class SobelEdgeAttention(nn.Module):
    """Low-b DWI Sobel edge attention module from the paper/patent."""

    def __init__(self, edge_channels: int = 64):
        super().__init__()
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            _group_norm(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, edge_channels, kernel_size=3, padding=1, bias=False),
            _group_norm(edge_channels),
            nn.Sigmoid(),
        )

    def forward(
        self, low_b: torch.Tensor, coarse: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grad_x = F.conv2d(low_b, self.sobel_x, padding=1)
        grad_y = F.conv2d(low_b, self.sobel_y, padding=1)
        edge = torch.sqrt(grad_x.square() + grad_y.square() + 1e-6)
        edge = edge / edge.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)

        attention = self.encoder(edge)
        edge_features = coarse * attention
        return edge_features, attention


class TransformerRefiner(nn.Module):
    """Transformer-based fine denoising stage."""

    def __init__(
        self,
        edge_channels: int = 64,
        embed_dim: int = 64,
        heads: int = 4,
        layers: int = 4,
        mlp_dim: int = 256,
        attention_resolution: Optional[int] = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.attention_resolution = attention_resolution
        self.input_projection = nn.Sequential(
            nn.Conv2d(edge_channels + 1, embed_dim, kernel_size=3, padding=1, bias=False),
            _group_norm(embed_dim),
            nn.GELU(),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)

        pos_size = attention_resolution or 32
        self.position = nn.Parameter(torch.zeros(1, embed_dim, pos_size, pos_size))
        nn.init.trunc_normal_(self.position, std=0.02)

        self.reconstruction = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=3, padding=1, bias=False),
            _group_norm(embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            _group_norm(embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, 1, kernel_size=3, padding=1, bias=True),
        )

    def forward(self, coarse: torch.Tensor, edge_features: torch.Tensor) -> torch.Tensor:
        full_features = self.input_projection(torch.cat([coarse, edge_features], dim=1))
        height, width = full_features.shape[-2:]

        if self.attention_resolution is not None:
            attn_size = (self.attention_resolution, self.attention_resolution)
            attn_features = F.interpolate(
                full_features, size=attn_size, mode="bilinear", align_corners=False
            )
        else:
            attn_features = full_features
            attn_size = (height, width)

        position = F.interpolate(self.position, size=attn_size, mode="bilinear", align_corners=False)
        tokens = (attn_features + position).flatten(2).transpose(1, 2)
        refined_tokens = self.transformer(tokens)
        refined = refined_tokens.transpose(1, 2).reshape(
            attn_features.shape[0], attn_features.shape[1], attn_size[0], attn_size[1]
        )

        if refined.shape[-2:] != (height, width):
            refined = F.interpolate(refined, size=(height, width), mode="bilinear", align_corners=False)

        residual = self.reconstruction(torch.cat([full_features, refined], dim=1))
        return coarse + residual


class CascadeEdgeAttentionDenoiser(nn.Module):
    """Paper-aligned cascade DWI denoising model.

    The forward pass supports either:
    - `model(noisy_high_b, low_b)`
    - `model(torch.cat([low_b, noisy_high_b], dim=1))`
    """

    def __init__(
        self,
        in_channels: int = 1,
        edge_channels: int = 64,
        dncnn_depth: int = 17,
        dncnn_features: int = 64,
        transformer_dim: int = 64,
        transformer_heads: int = 4,
        transformer_layers: int = 4,
        transformer_mlp_dim: int = 256,
        attention_resolution: Optional[int] = 32,
    ):
        super().__init__()
        if in_channels != 1:
            raise ValueError("The public release currently expects single-channel DWI inputs.")
        self.coarse_denoiser = DnCNNStage(1, dncnn_features, dncnn_depth)
        self.edge_attention = SobelEdgeAttention(edge_channels=edge_channels)
        self.refiner = TransformerRefiner(
            edge_channels=edge_channels,
            embed_dim=transformer_dim,
            heads=transformer_heads,
            layers=transformer_layers,
            mlp_dim=transformer_mlp_dim,
            attention_resolution=attention_resolution,
        )

    def forward(
        self,
        noisy_high_b: torch.Tensor,
        low_b: Optional[torch.Tensor] = None,
        return_stage1: bool = False,
        return_intermediate: bool = False,
    ):
        if low_b is None:
            if noisy_high_b.shape[1] != 2:
                raise ValueError("Pass low_b separately or provide a 2-channel tensor [low_b, noisy_high_b].")
            low_b = noisy_high_b[:, 0:1]
            noisy = noisy_high_b[:, 1:2]
        else:
            noisy = noisy_high_b

        coarse = self.coarse_denoiser(noisy)
        edge_features, edge_attention = self.edge_attention(low_b, coarse)
        final = self.refiner(coarse, edge_features)

        if return_intermediate:
            return {
                "final": final,
                "coarse": coarse,
                "edge_features": edge_features,
                "edge_attention": edge_attention,
            }
        if return_stage1:
            return final, coarse
        return final


class TwoStageMSELoss(nn.Module):
    """Paper loss: weighted MSE for coarse and final denoising outputs."""

    def __init__(self, coarse_weight: float = 0.5, final_weight: float = 0.5):
        super().__init__()
        self.coarse_weight = float(coarse_weight)
        self.final_weight = float(final_weight)

    def forward(
        self, final: torch.Tensor, coarse: torch.Tensor, target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        coarse_mse = F.mse_loss(coarse, target)
        final_mse = F.mse_loss(final, target)
        total = self.coarse_weight * coarse_mse + self.final_weight * final_mse
        return {"total": total, "coarse_mse": coarse_mse, "final_mse": final_mse}


class modeltrain(nn.Module):
    """Compatibility wrapper for the original `trainmain.py` call pattern.

    The old project creates models with:
        modeltrain(opts["learn"], opts["loss"], **opts["model"])

    Keep that interface, but route the model body to the paper-aligned cascade
    denoiser. This keeps the training loop nearly unchanged while replacing the
    model implementation.
    """

    def __init__(self, learn_opts=None, loss_opts=None, modeltype: str = "hpdn", **model_opts):
        super().__init__()
        self.learn_opts = learn_opts or {}
        self.loss_opts = loss_opts or {}

        cfg = model_opts.get(modeltype, {}) if isinstance(model_opts.get(modeltype, {}), dict) else {}
        base_ch = int(cfg.get("base_ch", 64))
        stage1_base_ch = int(cfg.get("stage1_base_ch", cfg.get("dncnn_features", base_ch)))

        self.model = CascadeEdgeAttentionDenoiser(
            in_channels=1,
            edge_channels=int(cfg.get("edge_channels", base_ch)),
            dncnn_depth=int(cfg.get("stage1_dncnn_depth", cfg.get("dncnn_depth", 17))),
            dncnn_features=stage1_base_ch,
            transformer_dim=int(cfg.get("transformer_dim", base_ch)),
            transformer_heads=int(cfg.get("transformer_heads", 4)),
            transformer_layers=int(cfg.get("transformer_layers", cfg.get("depth", 4))),
            transformer_mlp_dim=int(cfg.get("transformer_mlp_dim", base_ch * 4)),
            attention_resolution=cfg.get("attention_resolution", cfg.get("max_attn_res", 32)),
        )

    def forward(self, x: torch.Tensor, **kwargs):
        return self.model(x, **kwargs)
