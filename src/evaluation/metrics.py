"""Pooled Dice/IoU and symmetric surface HD95 in physical millimetres."""

import numpy as np
from scipy import ndimage


def confusion_counts(prediction, target):
    pred, true = np.asarray(prediction, dtype=bool), np.asarray(target, dtype=bool)
    if pred.shape != true.shape:
        raise ValueError("Prediction and target shapes differ")
    return {
        "tp": int(np.count_nonzero(pred & true)),
        "fp": int(np.count_nonzero(pred & ~true)),
        "fn": int(np.count_nonzero(~pred & true)),
        "tn": int(np.count_nonzero(~pred & ~true)),
    }


def overlap_metrics(tp, fp, fn, tn=0):
    """Both-empty masks score 1; do not smooth nonempty pooled counts."""
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "precision": tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0),
        "recall": tp / (tp + fn) if tp + fn else (1.0 if fp == 0 else 0.0),
    }


def hd95(prediction, target, spacing=(0.5, 0.5, 0.5)):
    """95th percentile of concatenated bidirectional surface distances.

    Six-connected surfaces. Both empty -> 0; exactly one empty -> infinity.
    Spacing is Z,Y,X. No failed case is silently dropped from the mean.
    """
    pred, true = np.asarray(prediction, bool), np.asarray(target, bool)
    if pred.shape != true.shape or pred.ndim != 3:
        raise ValueError("HD95 expects equally shaped 3D masks")
    if len(spacing) != 3 or min(spacing) <= 0:
        raise ValueError("Spacing must contain three positive values")
    if not pred.any() and not true.any():
        return 0.0
    if not pred.any() or not true.any():
        return float("inf")
    structure = ndimage.generate_binary_structure(3, 1)
    ps = pred ^ ndimage.binary_erosion(pred, structure, border_value=0)
    ts = true ^ ndimage.binary_erosion(true, structure, border_value=0)
    dt = ndimage.distance_transform_edt(~ts, sampling=spacing)
    dp = ndimage.distance_transform_edt(~ps, sampling=spacing)
    return float(np.percentile(np.concatenate((dt[ps], dp[ts])), 95))


class MetricAccumulator:
    def __init__(self, compute_hd95=True):
        self.counts = dict(tp=0, fp=0, fn=0, tn=0)
        self.rows = []
        self.compute_hd95 = compute_hd95

    def update(self, prediction, target, spacing, case_id):
        counts = confusion_counts(prediction, target)
        for key, value in counts.items():
            self.counts[key] += value
        row = {"case_id": case_id, **counts, **overlap_metrics(**counts)}
        if self.compute_hd95:
            row["hd95_mm"] = hd95(prediction, target, spacing)
        self.rows.append(row)
        return row

    def compute(self):
        if not self.rows:
            raise ValueError("Cannot evaluate an empty dataset")
        result = {"cases": len(self.rows), **self.counts, **overlap_metrics(**self.counts)}
        if self.compute_hd95:
            distances = np.array([row["hd95_mm"] for row in self.rows])
            finite = distances[np.isfinite(distances)]
            result.update(
                hd95_mm=float(distances.mean()),
                hd95_finite_mean_mm=float(finite.mean()) if finite.size else None,
                hd95_infinite_cases=int((~np.isfinite(distances)).sum()),
            )
        return result
