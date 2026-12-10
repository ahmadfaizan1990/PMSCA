"""PMSCA Eqs. 11-18, including explicitly named boundary-loss interpretations."""

import itertools

import torch
from torch import nn
from torch.nn import functional as F


def tversky_per_sample(p, y, alpha=0.3, beta=0.7, gamma=4 / 3, eps=1e-6):
    """Eq. 11-12. Empty-target samples use mean foreground probability.

    The explicit empty-target extension gives useful gradients on negative
    patches, where an epsilon-smoothed overlap ratio is nearly constant.
    """
    axes = tuple(range(1, p.ndim))
    tp = (p * y).sum(axes)
    fp = (p * (1 - y)).sum(axes)
    fn = ((1 - p) * y).sum(axes)
    score = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    loss = (1 - score).clamp_min(0).pow(gamma)
    return torch.where(y.sum(axes) > 0, loss, p.mean(axes).pow(gamma))


def adaptive_region_loss(
    p, y, grid=(2, 2, 2), a=0.3, b=0.4, eps=1e-6, detach_weights=False, regions=None
):
    """Eqs. 13-15; sum over regions and mean over batch.

    Optional regions is B,1,Z,Y,X with nonnegative integer anatomical IDs.
    Otherwise the volume is partitioned into a regular grid (documented
    assumption). Error statistics remain differentiable unless configured.
    """
    if regions is None:
        boundaries = [
            torch.linspace(0, n, g + 1).round().long().tolist()
            for n, g in zip(p.shape[2:], grid, strict=True)
        ]
        if any(g > n for g, n in zip(grid, p.shape[2:], strict=True)):
            raise ValueError("Adaptive region grid cannot exceed the prediction shape")
        chunks = []
        for index in itertools.product(*(range(g) for g in grid)):
            slices = tuple(
                slice(boundaries[d][k], boundaries[d][k + 1]) for d, k in enumerate(index)
            )
            chunks.append(
                (
                    p[(slice(None), slice(None), *slices)].flatten(1),
                    y[(slice(None), slice(None), *slices)].flatten(1),
                    None,
                )
            )
    else:
        if regions.shape != p.shape or (regions < 0).any():
            raise ValueError("Region IDs must be nonnegative and have target shape")
        chunks = [
            (p.flatten(1), y.flatten(1), (regions == value).flatten(1))
            for value in torch.unique(regions)
        ]
    total = p.new_zeros(p.shape[0])
    for prob, target, valid in chunks:
        mask = torch.ones_like(prob) if valid is None else valid.to(prob.dtype)
        tp = (prob * target * mask).sum(1)
        fp = (prob * (1 - target) * mask).sum(1)
        fn = ((1 - prob) * target * mask).sum(1)
        alpha = a + b * (fp + eps) / (fp + fn + eps)
        beta = a + b * (fn + eps) / (fp + fn + eps)
        if detach_weights:
            alpha, beta = alpha.detach(), beta.detach()
        region_loss = 1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)
        # Empty anatomical regions contribute zero; empty-foreground regions
        # use the same negative-patch extension as the main region objective.
        region_loss = torch.where(
            (target * mask).sum(1) > 0, region_loss, (prob * mask).sum(1) / mask.sum(1).clamp_min(1)
        )
        total = total + region_loss
    return total.mean()


class PMSCALoss(nn.Module):
    """The four terms of Eq. 18, with no silent signed-distance correction."""

    def __init__(
        self,
        alpha=0.3,
        beta=0.7,
        gamma=4 / 3,
        adaptive_a=0.3,
        adaptive_b=0.4,
        region_grid=(2, 2, 2),
        detach_adaptive_weights=False,
        adaptive_weight=1.0,
        deep_supervision_weight=1.0,
        boundary_weight=0.1,
        boundary_mode="proximity",
        boundary_sigma_mm=1.0,
        eps=1e-6,
    ):
        super().__init__()
        if boundary_mode not in {"proximity", "unsigned", "paper_signed"}:
            raise ValueError("Unknown boundary mode")
        if min(alpha, beta, gamma, eps, boundary_sigma_mm) <= 0:
            raise ValueError("Loss parameters must be positive")
        self.alpha, self.beta, self.gamma, self.eps = alpha, beta, gamma, eps
        self.a, self.b, self.grid = adaptive_a, adaptive_b, tuple(region_grid)
        self.detach = detach_adaptive_weights
        self.adaptive_weight, self.ds_weight = adaptive_weight, deep_supervision_weight
        self.boundary_weight = boundary_weight
        self.boundary_mode, self.sigma = boundary_mode, boundary_sigma_mm

    def region(self, p, y):
        return tversky_per_sample(p, y, self.alpha, self.beta, self.gamma, self.eps)

    def forward(self, outputs, target, distance=None, regions=None):
        logits = outputs["logits"].float()
        y = target.float()
        if logits.shape != y.shape:
            raise ValueError("Logits and targets must have identical B,1,Z,Y,X shape")
        if not torch.isfinite(y).all() or ((y < 0) | (y > 1)).any():
            raise ValueError("Targets must be finite binary probabilities")
        p = logits.sigmoid()
        main = self.region(p, y).mean()
        adaptive = (
            adaptive_region_loss(p, y, self.grid, self.a, self.b, self.eps, self.detach, regions)
            if self.adaptive_weight
            else p.sum() * 0
        )
        auxiliary = outputs.get("aux_logits", [])
        ds = p.sum() * 0
        if self.ds_weight and auxiliary:
            weights = outputs["scale_weights"].float().mean(dim=(2, 3, 4))
            if weights.shape[1] != len(auxiliary):
                raise ValueError("One scale weight is required per auxiliary head")
            # Eq. 16 does not specify how alpha_s(p) reduces against a scalar
            # Tversky loss. Use its spatial mean per sample; keep gate gradients.
            for s, aux in enumerate(auxiliary):
                prob = F.interpolate(
                    aux.float(), size=y.shape[2:], mode="trilinear", align_corners=False
                ).sigmoid()
                ds = ds + (weights[:, s] * self.region(prob, y)).mean()
        boundary = p.sum() * 0
        if self.boundary_weight:
            if distance is None or distance.shape != y.shape:
                raise ValueError("A signed distance map in mm with target shape is required")
            distance = distance.float()
            if self.boundary_mode == "proximity":
                weight = torch.exp(-distance.abs() / self.sigma)
            elif self.boundary_mode == "unsigned":
                weight = distance.abs()
            else:
                weight = distance
            boundary = (weight * (p - y).abs()).mean()
        total = (
            main
            + self.adaptive_weight * adaptive
            + self.ds_weight * ds
            + self.boundary_weight * boundary
        )
        return total, {
            "loss": total.detach(),
            "focal_tversky": main.detach(),
            "adaptive": adaptive.detach(),
            "deep_supervision": ds.detach(),
            "boundary": boundary.detach(),
        }
