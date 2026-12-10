"""Overlapping Gaussian-weighted inference with original-grid image export."""

import itertools

import numpy as np
import torch

from src.data.preprocess import enhance_patch


def starts(length, window, overlap):
    if length < window:
        raise ValueError("Pad dimensions before computing window starts")
    stride = max(1, int(round(window * (1 - overlap))))
    values = list(range(0, length - window + 1, stride))
    if values[-1] != length - window:
        values.append(length - window)
    return values


def gaussian_importance(size):
    weight = np.ones(size, np.float32)
    for axis, length in enumerate(size):
        coords = (np.arange(length) - (length - 1) / 2) / max(length / 8, 1)
        vector = np.exp(-0.5 * coords**2).astype(np.float32)
        shape = [1, 1, 1]
        shape[axis] = length
        weight *= vector.reshape(shape)
    return np.maximum(weight / weight.max(), 1e-3)


@torch.inference_mode()
def sliding_window_predict(
    model, volume, patch_size, device="cpu", overlap=0.5, batch_size=1, preprocess=None, lung=None
):
    """Predict arbitrary Z,Y,X volume; accumulate on CPU with bounded GPU usage.

    preprocess(hu_patch, lung_patch) applies identical patch enhancement and
    normalization to training. When omitted, volume must already be normalized.
    Windows completely outside the lung mask are skipped and assigned zero.
    Small inputs are padded and cropped back. No ground-truth positions used.
    """
    volume = np.asarray(volume, np.float32)
    patch_size = tuple(int(v) for v in patch_size)
    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError("Expected a finite Z,Y,X volume")
    if not 0 <= overlap < 1 or batch_size < 1:
        raise ValueError("Invalid overlap or window batch size")
    original = volume.shape
    pad = [(0, max(p - n, 0)) for n, p in zip(original, patch_size, strict=True)]
    array = np.pad(volume, pad, mode="constant", constant_values=-1000 if preprocess else 0)
    if lung is not None:
        if lung.shape != original:
            raise ValueError("Lung mask must match volume shape")
        lung = np.pad(np.asarray(lung, bool), pad, mode="constant")
    importance = gaussian_importance(patch_size)
    sums, counts = np.zeros(array.shape, np.float32), np.zeros(array.shape, np.float32)
    was_training = model.training
    model.eval()
    patches, locations = [], []

    def flush():
        if not patches:
            return
        batch = torch.from_numpy(np.stack(patches)[:, None]).to(device)
        probabilities = model(batch)["logits"].float().sigmoid().cpu().numpy()[:, 0]
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Non-finite model prediction")
        for prediction, region in zip(probabilities, locations, strict=True):
            sums[region] += prediction * importance
            counts[region] += importance
        patches.clear()
        locations.clear()

    try:
        for origin in itertools.product(
            *(starts(n, p, overlap) for n, p in zip(array.shape, patch_size, strict=True))
        ):
            region = tuple(
                slice(start, start + width) for start, width in zip(origin, patch_size, strict=True)
            )
            patch_lung = lung[region] if lung is not None else np.ones(patch_size, bool)
            if not patch_lung.any():
                continue
            patch = array[region]
            if preprocess:
                patch = preprocess(patch, patch_lung)
            patches.append(np.ascontiguousarray(patch, dtype=np.float32))
            locations.append(region)
            if len(patches) == batch_size:
                flush()
        flush()
    finally:
        model.train(was_training)
    if lung is None and (counts == 0).any():
        raise RuntimeError("Sliding-window coverage has a hole")
    result = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return result[tuple(slice(0, n) for n in original)]


def predict_hu_volume(model, hu, lung, config, device):
    data, evaluation = config["data"], config["evaluation"]
    return sliding_window_predict(
        model,
        hu,
        data["patch_size"],
        device,
        evaluation["overlap"],
        evaluation["window_batch_size"],
        preprocess=lambda patch, mask: enhance_patch(patch, mask, data["spacing"], data),
        lung=lung,
    )
