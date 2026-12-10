"""CT preprocessing, patch extraction, reader consensus, and patient splits."""

import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.spatial import ConvexHull, distance

from src.utils.io import atomic_json

from .annotations import consensus_mask, read_lidc_xml
from .medical_io import align_to_reference, dicom_sop_to_slice, image_from_array, read_volume, resample_isotropic


def ball(radius):
    axis = np.arange(-radius, radius+1)
    zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
    return zz*zz+yy*yy+xx*xx <= radius*radius


def estimate_lung_mask(hu, threshold=-500.0, radius=3):
    """Threshold, reject external air, retain up to two lungs, close/fill holes.

    Only in-plane borders identify exterior air; lungs may touch the first
    or last axial slice. Dense nodules are retained by slice-wise hole filling.
    Supplied lung masks are preferable for severely diseased or cropped scans.
    """
    labels, _ = ndimage.label(hu < threshold)
    border_ids = np.unique(np.concatenate((labels[:, 0, :].ravel(), labels[:, -1, :].ravel(),
                                           labels[:, :, 0].ravel(), labels[:, :, -1].ravel())))
    sizes = np.bincount(labels.ravel())
    sizes[border_ids] = 0
    sizes[0] = 0
    keep = [i for i in np.argsort(sizes)[-2:] if sizes[i] > 0]
    if not keep:
        raise ValueError("No internal lung component: supply lung_mask, or disable masking for cropped data")
    lung = np.isin(labels, keep)
    if radius:
        lung = ndimage.binary_closing(lung, structure=ball(radius), border_value=0)
    for z in range(lung.shape[0]):
        lung[z] = ndimage.binary_fill_holes(lung[z])
    if not lung.any():
        raise ValueError("Lung mask is empty after morphology")
    return lung


def robust_normalize(image, lung):
    values = image[lung]
    if not values.size:
        raise ValueError("Cannot normalize a patch without any lung voxels")
    lo, hi = np.percentile(values, (5, 95))
    trimmed = values[(values >= lo) & (values <= hi)]
    scale = max(float(trimmed.std()), 1.0)  # 1 HU floor for constant patches
    median = float(np.median(values))
    output = (image - median) / scale
    output[~lung] = 0.0
    return output.astype(np.float32), {"median": median, "std_5_95": scale}


def enhance_patch(hu, lung, spacing, config):
    """Shared train/eval/infer preprocessing; return a normalized float32 patch.

    Bilateral filtering precedes slice-wise CLAHE to keep sigma_r in HU.
    CLAHE maps HU linearly to 8-bit and back before robust normalization.
    The paper leaves this ordering and CLAHE dimensionality unresolved.
    """
    lo, hi = config["hu_range"]
    image = np.clip(hu, lo, hi).astype(np.float32)
    if config["bilateral"]:
        itk = sitk.GetImageFromArray(image)
        itk.SetSpacing(tuple(float(v) for v in reversed(spacing)))
        image = sitk.GetArrayFromImage(sitk.Bilateral(
            itk, domainSigma=float(config["bilateral_sigma_mm"]),
            rangeSigma=float(config["bilateral_sigma_hu"])))
    if config["clahe"]:
        clahe = cv2.createCLAHE(clipLimit=float(config["clahe_clip"]),
                                tileGridSize=tuple(config["clahe_grid"]))
        quantized = np.round((np.clip(image, lo, hi)-lo)*255/(hi-lo)).astype(np.uint8)
        image = np.stack([clahe.apply(plane) for plane in quantized]).astype(np.float32)
        image = image * ((hi-lo)/255) + lo
    return robust_normalize(image, np.asarray(lung, bool))[0]


def enhancement_signature(config):
    keys = ("hu_range", "clahe", "clahe_clip", "clahe_grid", "bilateral",
            "bilateral_sigma_mm", "bilateral_sigma_hu")
    return json.dumps({k: config[k] for k in keys}, sort_keys=True)


def signed_distance(mask, spacing):
    """Negative inside, positive outside, distances in mm.

    Empty/full masks have no in-domain interface: use a constant signed
    physical diagonal so the proximity boundary weight tends to zero.
    """
    mask = np.asarray(mask, bool)
    extent = float(np.linalg.norm(np.asarray(mask.shape)*np.asarray(spacing)))
    if not mask.any():
        return np.full(mask.shape, extent, np.float32)
    if mask.all():
        return np.full(mask.shape, -extent, np.float32)
    outside = ndimage.distance_transform_edt(~mask, sampling=spacing)
    inside = ndimage.distance_transform_edt(mask, sampling=spacing)
    return (outside-inside).astype(np.float32)


def extract_patch(array, center_zyx, size, fill=0):
    start = np.floor(np.asarray(center_zyx) - np.asarray(size)/2 + 0.5).astype(int)
    end = start + np.asarray(size)
    src_lo, src_hi = np.maximum(start, 0), np.minimum(end, array.shape)
    out = np.full(tuple(size), fill, dtype=array.dtype)
    if np.any(src_hi <= src_lo):
        raise ValueError("Patch centre lies outside the image")
    source = tuple(slice(int(a), int(b)) for a, b in zip(src_lo, src_hi, strict=True))
    dest = tuple(slice(int(a), int(b)) for a, b in zip(src_lo-start, src_hi-start, strict=True))
    out[dest] = array[source]
    return out


def max_inplane_diameter(mask, spacing):
    """Largest axial Feret diameter of voxel footprints, measured in mm.

    Prefer reader-supplied diameters in the manifest for exact cohort selection.
    """
    maximum = 0.0
    for plane in mask:
        coords = np.argwhere(plane)
        if not coords.size:
            continue
        # Pixel corners include the physical extent of a single-voxel lesion.
        corners = np.concatenate([coords + offset for offset in
                                  ((-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5))])
        corners = np.unique(corners, axis=0) * np.asarray(spacing[1:])
        hull = corners[ConvexHull(corners).vertices]
        maximum = max(maximum, float(distance.pdist(hull).max()))
    return maximum


def _path(base, value):
    path = Path(value)
    return path if path.is_absolute() else base / path


def _load_labels(record, base, original, target, threshold):
    if "lidc_xml" in record:
        sop_mapping = dicom_sop_to_slice(_path(base, record["image"]), record.get("series_uid"))
        annotations = read_lidc_xml(_path(base, record["lidc_xml"]), original, sop_mapping)
        groups = record.get("lidc_groups")
        if not groups:
            raise ValueError(f"Specify lidc_groups with annotations selected from {list(annotations)}")
        native = np.zeros(tuple(reversed(original.GetSize())), bool)
        for group in groups:
            keys = group["annotations"]
            if len(keys) != len(set(k.split(":", 1)[0] for k in keys)):
                raise ValueError("Each LIDC lesion group may contain at most one annotation per reader")
            native |= consensus_mask([annotations[key] for key in keys], threshold)
        mask_image = image_from_array(native.astype(np.uint8), original)
        return sitk.GetArrayFromImage(align_to_reference(mask_image, target)).astype(bool)
    paths = record.get("reader_masks")
    if paths is None:
        if "mask" not in record:
            raise ValueError("Each case needs mask, reader_masks, or lidc_xml + lidc_groups")
        paths = [record["mask"]]
    masks = []
    for item in paths:
        item = {"path": item} if isinstance(item, str) else item
        image = read_volume(_path(base, item["path"]))
        values = sitk.GetArrayFromImage(image)
        binary = values == item["label"] if "label" in item else values > 0
        aligned = align_to_reference(image_from_array(binary.astype(np.uint8), image), target)
        masks.append(sitk.GetArrayFromImage(aligned).astype(bool))
    return consensus_mask(masks, threshold)


def preprocess_image(image, config, lung_image=None):
    processed = resample_isotropic(image, config["spacing"])
    hu = sitk.GetArrayFromImage(processed).astype(np.float32)
    if not np.isfinite(hu).all():
        raise ValueError("CT contains NaN or infinity")
    hu = np.clip(hu, *config["hu_range"])
    if lung_image is not None:
        lung = sitk.GetArrayFromImage(align_to_reference(lung_image, processed)) > 0
    elif config["use_lung_mask"]:
        lung = estimate_lung_mask(hu, config["lung_threshold"], config["lung_radius"])
    else:
        lung = np.ones(hu.shape, bool)
    return processed, hu, lung


def make_patient_folds(records, folds=5, val_fraction=0.2, seed=42):
    """Outer test folds + independent inner validation drawn from remaining patients."""
    patient_ids = sorted({r["patient_id"] for r in records})
    if len(patient_ids) < folds:
        raise ValueError(f"Need at least {folds} distinct patients, got {len(patient_ids)}")
    shuffled = np.random.default_rng(seed).permutation(patient_ids)
    assignment = {str(patient): int(i % folds) for i, patient in enumerate(shuffled)}
    result = []
    for fold in range(folds):
        pool = sorted(p for p in patient_ids if assignment[p] != fold)
        if len(pool) < 2:
            raise ValueError("Need at least two remaining patients for train and validation")
        order = np.random.default_rng(seed+1000+fold).permutation(pool)
        n_val = min(len(pool)-1, max(1, int(round(len(pool)*val_fraction))))
        val = set(order[:n_val])
        split = {"train": [], "val": [], "test": []}
        for record in records:
            patient = record["patient_id"]
            key = "test" if assignment[patient] == fold else ("val" if patient in val else "train")
            split[key].append(record)
        result.append(split)
    return result, assignment


def _valid_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("case_id and nodule_id must use only letters, digits, dot, underscore, hyphen")
    return value


def prepare_dataset(manifest_path, output_dir, config, save_volumes=False):
    """Prepare NPZ patches and all five patient-separated fold manifests."""
    source, output = Path(manifest_path).resolve(), Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}. Use a fresh directory.")
    output.mkdir(parents=True, exist_ok=True)
    with source.open() as f:
        raw = json.load(f)
    cases = raw["cases"]
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("case_id must be unique across the manifest")
    cfg = config["data"]
    records, volumes = [], []
    rng = np.random.default_rng(config["seed"])
    from tqdm import tqdm
    for record in tqdm(cases, desc="Prepare CT cases"):
        case_id = _valid_id(record["case_id"])
        patient = str(record["patient_id"])
        if not patient:
            raise ValueError("A stable patient_id is required for every case")
        original = read_volume(_path(source.parent, record["image"]), record.get("series_uid"))
        supplied_lung = read_volume(_path(source.parent, record["lung_mask"])) if "lung_mask" in record else None
        ref, hu, lung = preprocess_image(original, cfg, supplied_lung)
        mask = _load_labels(record, source.parent, original, ref, cfg["consensus_threshold"])
        spacing = tuple(reversed(ref.GetSpacing()))
        candidates = []
        if "nodules" in record:
            for i, nodule in enumerate(record["nodules"]):
                center = tuple(reversed(ref.TransformPhysicalPointToContinuousIndex(
                    tuple(float(v) for v in nodule["center_lps_mm"]))))
                candidates.append((nodule.get("nodule_id", str(i)), center, nodule["diameter_mm"]))
        else:
            components, count = ndimage.label(mask)
            for index, bounds in enumerate(ndimage.find_objects(components), start=1):
                if bounds is None:
                    continue
                local = components[bounds] == index
                center = np.array(ndimage.center_of_mass(local)) + np.array([s.start for s in bounds])
                candidates.append((str(index), center, max_inplane_diameter(local, spacing)))
        minimum, maximum = cfg["diameter_range_mm"]
        selected = [(n, c, float(d)) for n, c, d in candidates if minimum <= float(d) <= maximum]
        # Optional negatives; not part of the reported nodule-centred protocol.
        for index in range(cfg["background_patches_per_case"]):
            for _ in range(1000):
                center = tuple(int(rng.integers(size)) for size in hu.shape)
                if lung[center] and not extract_patch(mask, center, cfg["patch_size"]).any():
                    selected.append((f"bg{index}", center, 0.0))
                    break
            else:
                raise ValueError(f"Could not sample a clean negative patch in {case_id}")
        for nodule_id, center, diameter in selected:
            patch_id = f"{case_id}__{_valid_id(nodule_id)}"
            folder = output / "patches"
            folder.mkdir(exist_ok=True)
            destination = folder / f"{patch_id}.npz"
            if destination.exists():
                raise ValueError(f"Duplicate patch ID {patch_id}")
            patch_hu = extract_patch(hu, center, cfg["patch_size"], cfg["hu_range"][0])
            patch_lung = extract_patch(lung, center, cfg["patch_size"], False)
            patch_mask = extract_patch(mask, center, cfg["patch_size"], False)
            if diameter > 0 and not patch_mask.any():
                raise ValueError(f"No consensus foreground near {patch_id}; check coordinates and labels")
            image = enhance_patch(patch_hu, patch_lung, spacing, cfg)
            np.savez_compressed(destination, image=image, image_hu=patch_hu,
                                lung=patch_lung.astype(np.uint8), mask=patch_mask.astype(np.uint8),
                                distance=signed_distance(patch_mask, spacing),
                                spacing=np.array(spacing, dtype=np.float32),
                                enhancement_signature=enhancement_signature(cfg))
            records.append({"id": patch_id, "case_id": case_id, "patient_id": patient,
                            "dataset": record.get("dataset", "unspecified"), "path": str(destination),
                            "diameter_mm": diameter, "center_zyx": np.asarray(center).tolist()})
        if save_volumes:
            volume_dir = output / "volumes" / case_id
            volume_dir.mkdir(parents=True, exist_ok=True)
            paths = {}
            for key, array in (("image", hu), ("mask", mask.astype(np.uint8)),
                               ("lung_mask", lung.astype(np.uint8))):
                path = volume_dir / f"{key}.nii.gz"
                sitk.WriteImage(image_from_array(array, ref), str(path))
                paths[key] = str(path)
            volumes.append({"id": case_id, "case_id": case_id, "patient_id": patient, **paths})
    if not records:
        raise ValueError("No eligible patches were extracted; check diameter range and annotations")
    split_folds, assignment = make_patient_folds(records, cfg["num_folds"], cfg["val_fraction"], config["seed"])
    for fold, splits in enumerate(split_folds):
        for name, items in splits.items():
            path = output / "splits" / f"fold_{fold}" / f"{name}.json"
            entries = [{**r, "path": os.path.relpath(r["path"], path.parent)} for r in items]
            atomic_json({"schema_version": 1, "records": entries}, path)
        if save_volumes:
            path = output / "splits" / f"fold_{fold}" / "test_volumes.json"
            entries = [{**r, **{k: os.path.relpath(r[k], path.parent) for k in ("image", "mask", "lung_mask")}}
                       for r in volumes if r["patient_id"] in assignment and assignment[r["patient_id"]] == fold]
            atomic_json({"schema_version": 1, "records": entries}, path)
    atomic_json({"patient_fold": assignment, "seed": config["seed"], "patches": len(records),
                 "preprocessing": cfg}, output / "preprocessing.json")
    return {"patches": len(records), "patients": len(assignment), "folds": len(split_folds)}
