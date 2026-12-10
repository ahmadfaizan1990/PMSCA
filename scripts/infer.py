"""Segment one raw CT/prepared patch, or a manifest of raw CT volumes."""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401

from src.data.medical_io import read_volume, restore_prediction
from src.data.preprocess import enhance_patch, enhancement_signature, preprocess_image
from src.evaluation.inference import predict_hu_volume
from src.training.trainer import load_checkpoint_model, resolve_device
from src.utils.io import atomic_json


@torch.inference_mode()
def infer_one(model, config, input_path, output, device, lung_path=None, series_uid=None):
    source, output = Path(input_path), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Inference output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    threshold = config["evaluation"]["threshold"]
    if source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as sample:
            image = np.asarray(sample["image"], np.float32)
            spacing = np.asarray(sample["spacing"], np.float32)
            if "enhancement_signature" in sample and str(
                sample["enhancement_signature"]
            ) != enhancement_signature(config["data"]):
                image = enhance_patch(
                    np.asarray(sample["image_hu"], np.float32),
                    np.asarray(sample["lung"], bool),
                    spacing,
                    config["data"],
                )
        if image.shape != tuple(config["data"]["patch_size"]) or not np.isfinite(image).all():
            raise ValueError("Invalid normalized input patch")
        if not np.allclose(spacing, config["data"]["spacing"]):
            raise ValueError("Patch spacing differs from checkpoint")
        tensor = torch.from_numpy(image[None, None]).to(device)
        probability = model(tensor)["logits"].sigmoid().cpu().numpy()[0, 0]
        if not np.isfinite(probability).all():
            raise FloatingPointError("Non-finite model prediction")
        np.savez_compressed(
            output / "prediction.npz",
            probability=probability,
            mask=(probability >= threshold).astype(np.uint8),
            spacing=spacing,
        )
        return {"input": str(source), "output": str(output / "prediction.npz"), "type": "patch"}
    original = read_volume(source, series_uid)
    reference, hu, lung = preprocess_image(
        original, config["data"], read_volume(lung_path) if lung_path else None
    )
    probability = predict_hu_volume(model, hu, lung, config, device)
    original_probability = restore_prediction(probability, reference, original, is_label=False)
    # Threshold after linear probability resampling, preserving native geometry.
    mask = sitk.Cast(original_probability >= threshold, sitk.sitkUInt8)
    sitk.WriteImage(original_probability, str(output / "probability.nii.gz"))
    sitk.WriteImage(mask, str(output / "mask.nii.gz"))
    return {
        "input": str(source),
        "output": str(output / "mask.nii.gz"),
        "type": "volume",
        "original_spacing_xyz": original.GetSpacing(),
        "original_size_xyz": original.GetSize(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input", help="NIfTI, MHD, DICOM series directory, or normalized prepared NPZ"
    )
    source.add_argument(
        "--manifest", help="JSON with cases [{case_id,image,optional lung_mask/series_uid}]"
    )
    parser.add_argument("--lung-mask")
    parser.add_argument("--series-uid")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    device = resolve_device(args.device)
    model, config, _ = load_checkpoint_model(args.checkpoint, device)
    results = []
    if args.input:
        results.append(
            infer_one(
                model, config, args.input, args.output, device, args.lung_mask, args.series_uid
            )
        )
    else:
        manifest = Path(args.manifest).resolve()
        with manifest.open() as f:
            cases = json.load(f)["cases"]
        if len({c["case_id"] for c in cases}) != len(cases):
            raise ValueError("Batch inference requires unique case_id values")
        for case in cases:
            case_id = str(case["case_id"])
            if Path(case_id).name != case_id or case_id in {".", ".."}:
                raise ValueError("Unsafe case_id")
            image_path = manifest.parent / case["image"]
            lung_path = manifest.parent / case["lung_mask"] if "lung_mask" in case else None
            results.append(
                infer_one(
                    model,
                    config,
                    image_path,
                    Path(args.output) / case_id,
                    device,
                    lung_path,
                    case.get("series_uid"),
                )
            )
    atomic_json({"predictions": results}, Path(args.output) / "inference.json")
    print(f"Wrote {len(results)} prediction(s) to {args.output}")


if __name__ == "__main__":
    main()
