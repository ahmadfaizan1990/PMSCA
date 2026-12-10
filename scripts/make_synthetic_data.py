"""Generate small CT phantoms solely for engineering checks, never clinical claims."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401

from src.utils.io import atomic_json


def generate(output, patients=10, seed=42):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Synthetic output directory is not empty")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices((40, 40, 40))
    cases = []
    for i in range(patients):
        center = np.array((20, 20, 20)) + rng.integers(-2, 3, 3)
        radius = 4.0 + 0.2 * (i % 3)
        mask = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2 <= radius**2
        lung = (zz - 20) ** 2 / 17**2 + (yy - 20) ** 2 / 15**2 + (xx - 20) ** 2 / 15**2 <= 1
        hu = np.full((40, 40, 40), -1000, np.float32)
        hu[lung] = rng.normal(-750, 20, np.count_nonzero(lung))
        hu[mask] = rng.normal(20, 10, np.count_nonzero(mask))
        stem = f"phantom_{i:03d}"
        paths = {}
        for name, array in (
            ("image", hu),
            ("mask", mask.astype(np.uint8)),
            ("lung_mask", lung.astype(np.uint8)),
        ):
            image = sitk.GetImageFromArray(array)
            image.SetSpacing((0.5,) * 3)
            image.SetOrigin((-20, 10, 30))
            path = output / f"{stem}_{name}.nii.gz"
            sitk.WriteImage(image, str(path))
            paths[name] = path.name
        center_lps = (np.array((-20, 10, 30)) + center[::-1] * 0.5).tolist()
        cases.append(
            {
                "case_id": stem,
                "patient_id": stem,
                "dataset": "synthetic",
                **paths,
                "nodules": [{"nodule_id": "0", "center_lps_mm": center_lps, "diameter_mm": radius}],
            }
        )
    atomic_json({"cases": cases}, output / "manifest.json")
    return output / "manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--patients", type=int, default=10)
    args = parser.parse_args()
    print(generate(args.output, args.patients))


if __name__ == "__main__":
    main()
