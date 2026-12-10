"""Evaluate a held-out patch manifest or labelled volumes with sliding windows."""

import argparse
import csv
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401

from src.data.dataset import build_loader, read_manifest
from src.data.medical_io import align_to_reference, read_volume
from src.data.preprocess import preprocess_image
from src.evaluation.inference import predict_hu_volume
from src.evaluation.metrics import MetricAccumulator
from src.training.trainer import load_checkpoint_model, resolve_device
from src.utils.io import atomic_json


@torch.inference_mode()
def evaluate(model, config, manifest, device, mode="patches", workers=0):
    metrics = MetricAccumulator(config["evaluation"]["compute_hd95"])
    config["data"]["num_workers"] = workers
    if mode == "patches":
        loader = build_loader(manifest, config, training=False)
        for batch in loader:
            probability = model(batch["image"].to(device))["logits"].sigmoid().cpu().numpy()[:, 0]
            if not np.isfinite(probability).all():
                raise FloatingPointError("Non-finite model predictions")
            for i, sample_id in enumerate(batch["id"]):
                metrics.update(
                    probability[i] >= config["evaluation"]["threshold"],
                    batch["mask"][i, 0].numpy(),
                    batch["spacing"][i].numpy(),
                    sample_id,
                )
    else:
        for record in read_manifest(manifest):
            image = read_volume(record["image"], record.get("series_uid"))
            lung_image = read_volume(record["lung_mask"]) if "lung_mask" in record else None
            reference, hu, lung = preprocess_image(image, config["data"], lung_image)
            target = (
                sitk.GetArrayFromImage(align_to_reference(read_volume(record["mask"]), reference))
                > 0
            )
            probability = predict_hu_volume(model, hu, lung, config, device)
            metrics.update(
                probability >= config["evaluation"]["threshold"],
                target,
                tuple(reversed(reference.GetSpacing())),
                record["id"],
            )
    return metrics.compute(), metrics.rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--mode", choices=["patches", "volumes"], default="patches")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", default="outputs/evaluation")
    args = parser.parse_args()
    device = resolve_device(args.device)
    model, config, _ = load_checkpoint_model(args.checkpoint, device)
    summary, rows = evaluate(model, config, args.manifest, device, args.mode, args.workers)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(
        {"protocol": args.mode, "checkpoint": str(Path(args.checkpoint).resolve()), **summary},
        output / "metrics.json",
    )
    with (output / "per_case.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Pooled Dice={summary['dice']:.6f}, IoU={summary['iou']:.6f}; cases={summary['cases']}")
    if "hd95_mm" in summary:
        print(
            f"Mean HD95={summary['hd95_mm']} mm; one-empty cases={summary['hd95_infinite_cases']}"
        )


if __name__ == "__main__":
    main()
