"""Validated NPZ patch dataset, paired 3D augmentation, and DataLoaders."""

import json
import os
import socket
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

from src.utils.seed import seed_worker

from .preprocess import enhance_patch, enhancement_signature, signed_distance


def read_manifest(path):
    path = Path(path).resolve()
    with path.open() as f:
        payload = json.load(f)
    if payload.get("schema_version") != 1 or not isinstance(payload.get("records"), list):
        raise ValueError("Expected schema_version: 1 and a records list")
    records = payload["records"]
    if not records:
        raise ValueError(f"Empty manifest: {path}")
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs in manifest")
    for record in records:
        if not record.get("patient_id"):
            raise ValueError("Every record must declare patient_id")
        for key in ("path", "image", "mask", "lung_mask"):
            if key in record:
                value = Path(record[key])
                record[key] = str(value if value.is_absolute() else path.parent / value)
    return records


def assert_disjoint_patients(*manifests):
    groups = [{r["patient_id"] for r in read_manifest(m)} for m in manifests]
    for i in range(len(groups)):
        for j in range(i+1, len(groups)):
            overlap = groups[i] & groups[j]
            if overlap:
                raise ValueError(f"Patient leakage between splits {i} and {j}: {sorted(overlap)}")


def augment(hu, mask, lung, config):
    """Uniform rotations about each of three axes and Gaussian noise in HU."""
    if np.random.random() >= config["augmentation_probability"]:
        return hu, mask, lung
    for axes in ((1, 2), (0, 2), (0, 1)):
        angle = np.random.uniform(-config["rotation_degrees"], config["rotation_degrees"])
        if angle:
            hu = ndimage.rotate(hu, angle, axes=axes, reshape=False, order=1,
                                 mode="constant", cval=config["hu_range"][0], prefilter=False)
            mask = ndimage.rotate(mask.astype(np.uint8), angle, axes=axes, reshape=False,
                                   order=0, mode="constant", cval=0, prefilter=False) > 0
            lung = ndimage.rotate(lung.astype(np.uint8), angle, axes=axes, reshape=False,
                                   order=0, mode="constant", cval=0, prefilter=False) > 0
    if config["noise_std_hu"]:
        noise = np.random.normal(0, config["noise_std_hu"], hu.shape).astype(np.float32)
        hu = hu + noise * lung
    return hu, mask, lung


class NoduleDataset(Dataset):
    def __init__(self, manifest, config, training=False):
        self.records = read_manifest(manifest)
        self.config = config.get("data", config)
        self.training = training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with np.load(record["path"], allow_pickle=False) as data:
            image = np.asarray(data["image"], np.float32)
            raw_mask = np.asarray(data["mask"])
            if not np.isin(raw_mask, [0, 1]).all():
                raise ValueError(f"{record['id']}: expected binary consensus mask")
            mask = raw_mask.astype(bool)
            spacing = np.asarray(data["spacing"], np.float32)
            if image.shape != tuple(self.config["patch_size"]) or mask.shape != image.shape:
                raise ValueError(f"{record['id']}: incompatible patch shape")
            if spacing.shape != (3,) or not np.allclose(spacing, self.config["spacing"]):
                raise ValueError(f"{record['id']}: spacing differs from configuration")
            if self.training:
                hu, mask, lung = augment(np.asarray(data["image_hu"], np.float32), mask,
                                         np.asarray(data["lung"], bool), self.config)
                image = enhance_patch(hu, lung, spacing, self.config)
                dist = signed_distance(mask, spacing)
            else:
                signature = str(data["enhancement_signature"]) if "enhancement_signature" in data else None
                if signature != enhancement_signature(self.config):
                    image = enhance_patch(np.asarray(data["image_hu"], np.float32),
                                          np.asarray(data["lung"], bool), spacing, self.config)
                dist = np.asarray(data["distance"], np.float32)
        if dist.shape != mask.shape or not np.isfinite(image).all() or not np.isfinite(dist).all():
            raise ValueError(f"Invalid image or distance map: {record['id']}")
        return {"image": torch.from_numpy(np.ascontiguousarray(image[None])),
                "mask": torch.from_numpy(mask.astype(np.float32)[None]),
                "distance": torch.from_numpy(np.ascontiguousarray(dist[None])),
                "spacing": torch.from_numpy(spacing), "id": record["id"],
                "patient_id": record["patient_id"]}


def build_loader(manifest, config, training=False):
    generator = torch.Generator().manual_seed(config["seed"] + (0 if training else 1))
    dataset = NoduleDataset(manifest, config, training)
    workers = config["data"]["num_workers"]
    if workers and os.name == "posix":
        try:
            # PyTorch tensor sharing uses a local UNIX socket. Restricted hosts
            # may prohibit its creation; fail over before a worker queue hangs.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM):
                pass
        except PermissionError:
            warnings.warn("Local IPC sockets are unavailable; using num_workers=0.",
                          RuntimeWarning, stacklevel=2)
            workers = 0
    # Spawn avoids inheriting initialized OpenMP/ITK thread-pool locks after
    # loading a model in the parent, and matches Windows worker semantics.
    worker_options = {"multiprocessing_context": "spawn"} if workers else {}
    return DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=training,
                       num_workers=workers, pin_memory=torch.cuda.is_available(),
                       drop_last=False, worker_init_fn=seed_worker, generator=generator,
                       persistent_workers=False, **worker_options)
