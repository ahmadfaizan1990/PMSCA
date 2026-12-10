"""Progressive multi-scale context-aware hybrid 3D segmentation network."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .layers import (
    ConvNeXtBlock3D,
    DecoderStage,
    Downsample3D,
    PatchTransformer3D,
    ScaleAdaptiveFusion,
    group_norm,
)


class PMSCA(nn.Module):
    """Return logits, four shallow-to-deep auxiliary logits, and scale weights.

    Input/output: B,1,Z,Y,X. Input dimensions must be multiples of 16.
    See docs/fidelity.md for the resolution and block-depth assumptions.
    """

    def __init__(
        self,
        in_channels=1,
        channels=(96, 192, 384, 768),
        depths=(2, 2, 2, 2),
        kernels=(7, 5, 3, 3),
        expansion=4,
        norm_groups=8,
        fusion_grid=(16, 16, 16),
        embed_dim=768,
        token_patch=(4, 4, 4),
        transformer_depth=2,
        attention_heads=6,
        mlp_ratio=4,
        dropout=0.0,
        decoder_depth=1,
        checkpoint_blocks=True,
        use_safa=True,
        use_scale_attention=True,
    ):
        super().__init__()
        if not len(channels) == len(depths) == len(kernels) == 4:
            raise ValueError("Exactly four encoder stages are required")
        if any(int(v) <= 0 for v in (*channels, *depths, expansion, norm_groups, decoder_depth)):
            raise ValueError("Channels, depths, expansion, and group count must be positive")
        self.in_channels = in_channels
        self.checkpoint_blocks = checkpoint_blocks
        self.use_safa = use_safa
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, channels[0], 3, stride=2, padding=1),
            group_norm(channels[0], norm_groups),
            nn.GELU(),
        )
        self.stages = nn.ModuleList(
            nn.Sequential(*[ConvNeXtBlock3D(c, k, expansion, norm_groups) for _ in range(n)])
            for c, k, n in zip(channels, kernels, depths, strict=True)
        )
        self.downsamples = nn.ModuleList(
            Downsample3D(channels[i], channels[i + 1], norm_groups) for i in range(3)
        )
        if use_safa:
            self.safa = ScaleAdaptiveFusion(channels, embed_dim, fusion_grid, use_scale_attention)
        else:
            self.bottleneck_projection = nn.Conv3d(channels[-1], embed_dim, 1)
        self.fusion_grid = tuple(fusion_grid)
        self.transformer = PatchTransformer3D(
            embed_dim,
            fusion_grid,
            token_patch,
            transformer_depth,
            attention_heads,
            mlp_ratio,
            dropout,
        )
        dec_channels = list(reversed(channels))
        self.decoder = nn.ModuleList(
            DecoderStage(
                embed_dim if i == 0 else dec_channels[i - 1],
                c,
                expansion,
                norm_groups,
                decoder_depth,
                upsample=i > 0,
            )
            for i, c in enumerate(dec_channels)
        )
        final_channels = max(4, channels[0] // 2)
        self.final = nn.Sequential(
            nn.ConvTranspose3d(channels[0], final_channels, 2, stride=2),
            ConvNeXtBlock3D(final_channels, 3, expansion, norm_groups),
            nn.Conv3d(final_channels, 1, 1),
        )

    def _run(self, module, *args):
        if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected B,{self.in_channels},Z,Y,X; got {tuple(x.shape)}")
        if any(s < 16 or s % 16 for s in x.shape[2:]):
            raise ValueError("Spatial dimensions must be positive multiples of 16")
        original_shape = x.shape[2:]
        x = self.stem(x)
        features = []
        for i, stage in enumerate(self.stages):
            if i:
                x = self.downsamples[i - 1](x)
            x = self._run(stage, x)
            features.append(x)
        if self.use_safa:
            fused, weights = self._run(self.safa, features)
        else:
            fused = F.interpolate(
                self.bottleneck_projection(features[-1]),
                size=self.fusion_grid,
                mode="trilinear",
                align_corners=False,
            )
            weights = fused.new_zeros((x.shape[0], 4, *self.fusion_grid))
            weights[:, -1] = 1
        x = self._run(self.transformer, fused)
        aux = []
        for decoder, skip in zip(self.decoder, reversed(features), strict=True):
            x, prediction = self._run(decoder, x, skip)
            aux.append(prediction)
        logits = self.final(x)
        if logits.shape[2:] != original_shape:
            logits = F.interpolate(
                logits, size=original_shape, mode="trilinear", align_corners=False
            )
        return {"logits": logits, "aux_logits": list(reversed(aux)), "scale_weights": weights}


def build_model(config: dict) -> PMSCA:
    """Build from either the full configuration or its model subsection."""
    return PMSCA(**config.get("model", config))
