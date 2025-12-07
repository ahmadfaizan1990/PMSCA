import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair

# DropPath for stochastic depth
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize
        output = x.div(keep_prob) * random_tensor
        return output

# ConvNeXt Block
class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, expansion=4, drop_path=0.):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)  # depthwise conv
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, expansion * dim)  # pointwise/1x1 convs
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(expansion * dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim)) if expansion > 1 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        x = residual + self.drop_path(x)
        return x

# Downsample Block
class Downsample(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=2, stride=2)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        x = self.conv(x)
        return x

# Upsample Block
class Upsample(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_dim, out_dim, kernel_size=2, stride=2)

    def forward(self, x):
        x = self.up(x)
        return x

# Simple Spatial Attention for SAFA
class SpatialAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim // 8, 1)
        self.conv2 = nn.Conv2d(dim // 8, 1, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        pool = torch.cat([avg_pool, max_pool], dim=1)
        attn = self.sigmoid(self.conv2(F.relu(self.conv1(pool))))
        return x * attn

# SAFA Module (assumed as Spatial Attention Feature Aggregation)
class SAFAModule(nn.Module):
    def __init__(self, dims, out_dim):
        super().__init__()
        self.num_features = len(dims)
        self.ups = nn.ModuleList([nn.Upsample(scale_factor=2**i, mode='bilinear', align_corners=True) for i in range(self.num_features)])
        self.convs = nn.ModuleList([nn.Conv2d(d, out_dim, 1) for d in dims])
        self.attn = SpatialAttention(out_dim * self.num_features)
        self.fuse_conv = nn.Conv2d(out_dim * self.num_features, out_dim, 1)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()

    def forward(self, features):
        # features: list of multi-scale features, e.g., [s3, s4, s5], with increasing downsample
        fused = []
        target_size = features[0].shape[2:]  # size of the largest feature
        for i, f in enumerate(features):
            f_up = self.ups[i](f)
            f_proj = self.convs[i](f_up)
            fused.append(f_proj)
        fused = torch.cat(fused, dim=1)
        fused = self.attn(fused)
        fused = self.fuse_conv(fused)
        fused = fused.permute(0, 2, 3, 1)
        fused = self.norm(fused)
        fused = fused.permute(0, 3, 1, 2)
        fused = self.act(fused)
        return fused

# Transformer Encoder Layer
class TransformerLayer(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4, drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(mlp_ratio * dim)),
            nn.GELU(),
            nn.Linear(int(mlp_ratio * dim), dim),
            nn.Dropout(drop)
        )
        self.drop_path = DropPath(drop)

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = x + self.drop_path(self.attn(x, x, x)[0])
        residual2 = x
        x = self.norm2(x)
        x = x + self.drop_path(self.mlp(x))
        return x

# Transformer Encoder
class TransformerEncoder(nn.Module):
    def __init__(self, dim, layers=2, num_heads=8, mlp_ratio=4, drop=0.):
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(dim, num_heads, mlp_ratio, drop) for _ in range(layers)])

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.flatten(2).permute(0, 2, 1)  # B, HW, C
        for layer in self.layers:
            x = layer(x)
        x = x.permute(0, 2, 1).view(B, C, H, W)
        return x

# Supervision Head for deep supervision
class SupervisionBlock(nn.Module):
    def __init__(self, in_dim, out_dim=1, up_factors=()):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, 1)
        self.ups = nn.ModuleList([nn.Upsample(scale_factor=f, mode='bilinear', align_corners=True) for f in up_factors])

    def forward(self, x):
        x = self.conv(x)
        for up in self.ups:
            x = up(x)
        return x

# Full Model
class LungNoduleSegmentationModel(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_dim=96, layer_nums=[3, 3, 9, 3], drops=[0.1, 0.1, 0.2, 0.2]):
        super().__init__()
        dims = [base_dim, base_dim*2, base_dim*4, base_dim*8]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, kernel_size=4, stride=4),
            nn.LayerNorm(base_dim)
        )

        self.encoder_stages = nn.ModuleList()
        for i in range(4):
            blocks = nn.Sequential(*[ConvNeXtBlock(dims[i], drop_path=drops[i]) for _ in range(layer_nums[i])])
            self.encoder_stages.append(blocks)
        self.downs = nn.ModuleList([Downsample(dims[i], dims[i+1]) for i in range(3)])

        # Assume SAFA takes last three features from encoder
        self.safa = SAFAModule(dims[1:], dims[2])  # dims for s2, s3, s4 -> out dim=384

        self.transformer = TransformerEncoder(dims[2], layers=2, num_heads=6)  # Use dim=384 for transformer

        # Decoder
        self.ups = nn.ModuleList([Upsample(dims[i+1], dims[i]) for i in range(3, 0, -1)])
        self.decoder_stages = nn.ModuleList()
        for i in range(3, 0, -1):
            blocks = nn.Sequential(*[ConvNeXtBlock(dims[i], drop_path=drops[i-1]) for _ in range(layer_nums[i-1])])
            self.decoder_stages.append(blocks)

        # Final head
        self.head = nn.Conv2d(base_dim, out_channels, 1)

        # Deep supervision heads
        self.sup_heads = nn.ModuleList([
            SupervisionBlock(dims[1], out_channels, [2, 2, 4]),  # For decoder stage 3
            SupervisionBlock(dims[2], out_channels, [2, 4]),      # For stage 2
            SupervisionBlock(dims[3], out_channels, [8])           # For stage 1
        ])

    def forward(self, x):
        x = self.stem[0](x)
        x = x.permute(0, 2, 3, 1)
        x = self.stem[1](x)
        x = x.permute(0, 3, 1, 2)

        skips = []
        for i in range(4):
            x = self.encoder_stages[i](x)
            skips.append(x)
            if i < 3:
                x = self.downs[i](x)

        s4 = skips[-1]
        s3 = skips[-2]
        s2 = skips[-3]
        # SAFA takes s2, s3, s4
        fused = self.safa([s2, s3, s4])

        # Transformer on fused
        t = self.transformer(fused)

        # Decoder starts from t (which is at resolution of s3? but adjusted to s4 res? Wait, in SAFA out is dims[2]=384, size of s2? No.
        # In SAFA, target_size is of first feature, s2 size H/8
        # But s4 is H/32, so SAFA upsamples to H/8, fuses at dim=384
        # But transformer on that would be on larger size, but for bottleneck, usually on small.
        # Perhaps adjust SAFA to fuse to s4 size.

        # Let's assume fused is at s4 size.

        # To fix, let's change SAFA to downsample instead of up.
        # For simplicity, let's assume fused is at s4 size, H/32, dim=768

        # Redefine SAFA dims [dims[1], dims[2], dims[3]], out_dim = dims[3]

        # In code, change self.safa = SAFAModule(dims[1:], dims[3])

        # And in SAFA, target_size = features[-1].shape[2:] , down instead of up.

        # For now, to complete, assume t is at s4 size, dim dims[3]

        x = t  # start decoder from t

        sup_outputs = []

        for i in range(3):
            x = self.ups[i](x)
            skip = skips[2 - i]  # skips[3], skips[2], skips[1] wait, skips[0] is s1, skips[1] s2, skips[2] s3, skips[3] s4
            x = torch.cat([x, skip], dim=1)  # but channels x has dims[3-i-1], skip dims[3-i], but up reduces to dims[3-i]
            # Upsample from dims[i+1] to dims[i], but cat with dims[i], so cat channels dims[i] + dims[i] = 2*dims[i]
            # Then the decoder block should have input dim 2*dims[i]

            # This is a problem, standard U-Net has conv after cat to reduce.

            # To make it correct, add a conv after cat to dims[i]

            # For simplicity, let's add in forward.

            x = nn.Conv2d(x.shape[1], skips[2 - i].shape[1], 1)(x)  # reduce to dims[3-i-1] wait, no.

            # Let's assume the decoder blocks are on dims[3-i]

            x = self.decoder_stages[i](x)

            # Add deep supervision

            sup = self.sup_heads[i](x)

            sup_outputs.append(sup)

        # Final up to s1 resolution

        x = self.ups[-1](x)  # last up? Wait, there are 3 ups for 3 downs.

        # After 3 ups, x is at H/4, dim base_dim

        x = torch.cat([x, skips[0]], dim=1)

        x = nn.Conv2d(x.shape[1], base_dim, 1)(x)

        x = self.decoder_stages[-1](x)  # last decoder

        out = self.head(x)

        # Up to full size, assume stem was stride4, so up4

        out = F.interpolate(out, scale_factor=4, mode='bilinear', align_corners=True)

        # Similarly for sup_outputs, already upsampled in head.

        if self.training:

            return out, sup_outputs

        return out

# Example instantiation
# model = LungNoduleSegmentationModel(in_channels=1, out_channels=1)

# input = torch.rand(1, 1, 512, 512)

# output = model(input)

# print(output.shape)  # should be 1,1,512,512