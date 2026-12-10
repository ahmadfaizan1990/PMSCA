"""3D ConvNeXt, voxel-wise SAFA, patch embedding, and pre-LN attention.

All spatial tensors use B,C,Z,Y,X; tokens use B,N,C. No pretrained model
or third-party architecture implementation is used.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def group_norm(channels: int, requested_groups: int) -> nn.GroupNorm:
    """Use the greatest valid divisor no larger than requested_groups."""
    return nn.GroupNorm(math.gcd(channels, requested_groups), channels)


class ConvNeXtBlock3D(nn.Module):
    """Depthwise spatial mixing before pointwise expansion/compression (Eq. 1)."""

    def __init__(self, channels: int, kernel: int = 3, expansion: int = 4, groups: int = 8):
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError("ConvNeXt kernels must be positive and odd")
        self.depthwise = nn.Conv3d(channels, channels, kernel, padding=kernel // 2, groups=channels)
        self.norm = group_norm(channels, groups)
        self.expand = nn.Conv3d(channels, channels * expansion, 1)
        self.compress = nn.Conv3d(channels * expansion, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.gelu(self.norm(self.depthwise(x)))
        return x + self.compress(F.gelu(self.expand(z)))


class Downsample3D(nn.Module):
    """Stride-two depthwise downsampling, followed by channel projection."""

    def __init__(self, in_channels: int, out_channels: int, groups: int):
        super().__init__()
        self.net = nn.Sequential(
            group_norm(in_channels, groups),
            nn.Conv3d(in_channels, in_channels, 2, stride=2, groups=in_channels),
            nn.Conv3d(in_channels, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ScaleAdaptiveFusion(nn.Module):
    """Eqs. 2-5: project, align, local scale softmax, weighted sum, 1x1 mix.

    Projection precedes interpolation to reduce work. A pointwise affine
    projection commutes with this linear spatial interpolation. The logit
    head on concatenated features is evaluated as a sum of weight slices,
    avoiding allocation of an additional B,4D,Z,Y,X concatenation.
    """

    def __init__(self, channels, embed_dim: int, grid, use_attention: bool = True):
        super().__init__()
        self.grid = tuple(grid)
        self.embed_dim = embed_dim
        self.use_attention = use_attention
        self.projections = nn.ModuleList(nn.Conv3d(c, embed_dim, 1) for c in channels)
        self.gate = nn.Conv3d(len(channels) * embed_dim, len(channels), 1)
        self.mix = nn.Conv3d(embed_dim, embed_dim, 1)

    def forward(self, features):
        aligned = [
            F.interpolate(proj(x), size=self.grid, mode="trilinear", align_corners=False)
            for proj, x in zip(self.projections, features, strict=True)
        ]
        if self.use_attention:
            logits = sum(
                F.conv3d(x, self.gate.weight[:, i * self.embed_dim : (i + 1) * self.embed_dim])
                for i, x in enumerate(aligned)
            )
            logits = logits + self.gate.bias[None, :, None, None, None]
            weights = logits.float().softmax(dim=1).to(aligned[0].dtype)
        else:
            weights = aligned[0].new_full(
                (aligned[0].shape[0], len(aligned), *self.grid), 1.0 / len(aligned)
            )
        fused = sum(x * weights[:, i : i + 1] for i, x in enumerate(aligned))
        return self.mix(fused), weights


class TransformerBlock(nn.Module):
    """Eqs. 8-9: pre-LN multi-head attention and GELU MLP with residuals."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError("Embedding width must be divisible by attention heads")
        self.heads, self.head_dim, self.dropout = heads, dim // heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        attended = attended.transpose(1, 2).reshape(b, n, c)
        x = x + F.dropout(self.proj(attended), self.dropout, training=self.training)
        return x + self.mlp(self.norm2(x))


class PatchTransformer3D(nn.Module):
    """Non-overlapping flatten+linear patch mapping, implemented as Conv3d."""

    def __init__(self, dim, grid, patch, depth, heads, mlp_ratio, dropout):
        super().__init__()
        if any(g % p for g, p in zip(grid, patch, strict=True)):
            raise ValueError("Each fusion-grid dimension must be divisible by token_patch")
        self.token_grid = tuple(g // p for g, p in zip(grid, patch, strict=True))
        self.embedding = nn.Conv3d(dim, dim, tuple(patch), stride=tuple(patch))
        self.position = nn.Parameter(torch.zeros(1, math.prod(self.token_grid), dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(
            *[TransformerBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.embedding(x)
        b, c, d, h, w = x.shape
        x = x.flatten(2).transpose(1, 2) + self.position
        x = self.norm(self.blocks(x))
        return x.transpose(1, 2).reshape(b, c, d, h, w)


class DecoderStage(nn.Module):
    """Transposed-convolution upsampling, skip concatenation, ConvNeXt refinement."""

    def __init__(self, in_channels, out_channels, expansion, groups, depth, upsample=True):
        super().__init__()
        self.up = (
            nn.ConvTranspose3d(in_channels, out_channels, 2, stride=2)
            if upsample
            else nn.Conv3d(in_channels, out_channels, 1)
        )
        self.merge = nn.Conv3d(2 * out_channels, out_channels, 1)
        self.refine = nn.Sequential(
            *[ConvNeXtBlock3D(out_channels, 3, expansion, groups) for _ in range(depth)]
        )
        self.head = nn.Conv3d(out_channels, 1, 1)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = self.refine(self.merge(torch.cat((x, skip), dim=1)))
        return x, self.head(x)
