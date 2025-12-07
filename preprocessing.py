import os
import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage.exposure import equalize_adapthist
from scipy.ndimage import gaussian_filter
import random
from tqdm import tqdm

# ======================== CONFIGURATION ========================
TARGET_SPACING = (0.5, 0.5, 0.5)   # mm
CROP_INTENSITY_RANGE = (-1000, 400)  # HU clipping
CLAHE_CLIP_LIMIT = 2.0
CLAHE_KERNEL_SIZE = (8, 8, 8)
BILATERAL_SIGMA_SPATIAL = 1.0   # mm
BILATERAL_SIGMA_INTENSITY = 50.0  # HU
GAUSSIAN_SIGMA = 0.5  # mm, for light smoothing after CLAHE
RANDOM_ROTATION_ANGLES = (-15, 15)   # degrees
RANDOM_INTENSITY_SHIFT_STD = 0.25   # ΔI ~ N(0, 0.25²)
Z_SCORE_NORM_PERCENTILES = (5, 95)   # 5th-95th percentile normalization
# ==============================================================

def resample_itk(image, spacing, new_spacing=TARGET_SPACING, is_label=False):
    """Resample 3D image to isotropic spacing using SimpleITK"""
    resampler = sitk.ResampleImageFilter()
    if is_label:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resampler.SetInterpolator(sitk.sitkBSpline)

    original_size = image.GetSize()
    original_spacing = image.GetSpacing()

    new_size = [
        int(round(original_size[i] * (original_spacing[i] / new_spacing[i])))
        for i in range(3)
    ]

    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetDefaultPixelValue(-1000 if not is_label else 0)

    resampled = resampler.Execute(image)
    return resampled

def clip_hu(image_array):
    """Step 1: Clip intensities to [-1000, 400] HU"""
    lower, upper = CROP_INTENSITY_RANGE
    image_array = np.clip(image_array, lower, upper)
    return image_array

def adaptive_histogram_equalization(volume):
    """Step 2: 3D CLAHE with 8×8×8 grid"""
    # SimpleITK doesn't support 3D CLAHE directly → use skimage on numpy
    volume_norm = (volume - volume.min()) / (volume.ptp() + 1e-8)  # [0,1]
    clahe_volume = equalize_adapthist(
        volume_norm,
        kernel_size=CLAHE_KERNEL_SIZE,
        clip_limit=CLAHE_CLIP_LIMIT,
        nbins=256
    )
    # Rescale back to original HU range
    clahe_volume = clahe_volume * (volume.max() - volume.min()) + volume.min()
    return clahe_volume

def edge_preserving_bilateral_filter(volume, spacing):
    """Step 3: 3D bilateral filtering with σ_s = 1.0 mm, σ_r = 50 HU"""
    sigma_spatial_pixels = [BILATERAL_SIGMA_SPATIAL / s for s in spacing]
    filtered = ndimage.gaussian_filter(
        volume,
        sigma=sigma_spatial_pixels,
        mode='constant',
        truncate=3.0
    )
    # Approximate bilateral using difference of Gaussians on intensity
    # This is a fast approximation used in many medical papers
    sigma_range = BILATERAL_SIGMA_INTENSITY
    weight = np.exp(-((volume - filtered)**2) / (2 * sigma_range**2))
    bilateral = weight * filtered + (1 - weight) * volume
    return bilateral

def light_gaussian_smoothing(volume, spacing):
    """Light masking (σ = 0.5 mm) after CLAHE"""
    sigma = [GAUSSIAN_SIGMA / s for s in spacing]
    return ndimage.gaussian_filter(volume, sigma=sigma, mode='constant')

def z_score_normalization(volume):
    """Robust z-score using 5th–95th percentile (Eq. 19 in paper)"""
    p5 = np.percentile(volume, Z_SCORE_NORM_PERCENTILES[0])
    p95 = np.percentile(volume, Z_SCORE_NORM_PERCENTILES[1])
    I_clipped = np.clip(volume, p5, p95)
    mean_val = I_clipped.mean()
    std_val = I_clipped.std()
    normalized = (volume - mean_val) / (std_val + 1e-8)
    return normalized

def random_rotation_3d(volume, label=None):
    """Random rotation in range [-15°, 15°] on all three axes"""
    if random.random() > 0.5:
        return volume, label

    angles = [
        np.random.uniform(RANDOM_ROTATION_ANGLES[0], RANDOM_ROTATION_ANGLES[1]),
        np.random.uniform(RANDOM_ROTATION_ANGLES[0], RANDOM_ROTATION_ANGLES[1]),
        np.random.uniform(RANDOM_ROTATION_ANGLES[0], RANDOM_ROTATION_ANGLES[1])
    ]
    volume_rot = ndimage.rotate(volume, angles[0], axes=(1, 2), reshape=False, order=1)
    volume_rot = ndimage.rotate(volume_rot, angles[1], axes=(0, 2), reshape=False, order=1)
    volume_rot = ndimage.rotate(volume_rot, angles[2], axes=(0, 1), reshape=False, order=1)

    if label is not None:
        label_rot = ndimage.rotate(label, angles[0], axes=(1, 2), reshape=False, order=0, cval=0)
        label_rot = ndimage.rotate(label_rot, angles[1], axes=(0, 2), reshape=False, order=0, cval=0)
        label_rot = ndimage.rotate(label_rot, angles[2], axes=(0, 1), reshape=False, order=0, cval=0)
        return volume_rot, label_rot.astype(np.uint8)
    return volume_rot

def random_intensity_augmentation(volume):
    """ΔI ~ N(0, 0.25²)"""
    if random.random() > 0.5:
        noise = np.random.normal(0, RANDOM_INTENSITY_SHIFT_STD, volume.shape)
        volume = volume + noise.astype(np.float32)
    return volume

# ======================== MAIN PREPROCESSING FUNCTION ========================
def preprocess_lidc_lndb_scan(ct_path, label_path=None, save_dir=None, apply_augmentation=False):
    """
    Full preprocessing pipeline exactly as described in your paper.
    Works for both LIDC-IDRI and LNDb.
    """
    # 1. Load CT
    ct_itk = sitk.ReadImage(ct_path)
    ct_array = sitk.GetArrayFromImage(ct_itk)  # Z, Y, X
    spacing = ct_itk.GetSpacing()[::-1]  # (z, y, x) -> match numpy
    origin = ct_itk.GetOrigin()
    direction = ct_itk.GetDirection()

    # Load label if exists
    if label_path:
        label_itk = sitk.ReadImage(label_path)
        label_array = sitk.GetArrayFromImage(label_itk)
    else:
        label_array = None

    print(f"Original spacing: {spacing}, shape: {ct_array.shape}")

    # 2. Resample to isotropic 0.5mm³
    ct_itk_resampled = resample_itk(ct_itk, spacing, TARGET_SPACING, is_label=False)
    ct_resampled = sitk.GetArrayFromImage(ct_itk_resampled)

    if label_array is not None:
        label_itk_resampled = resample_itk(label_itk, spacing, TARGET_SPACING, is_label=True)
        label_resampled = sitk.GetArrayFromImage(label_itk_resampled)
    else:
        label_resampled = None

    new_spacing = TARGET_SPACING

    # 3. Clip HU to [-1000, 400]
    ct = clip_hu(ct_resampled)

    # 4. Adaptive Contrast Enhancement: 3D CLAHE
    ct = adaptive_histogram_equalization(ct)

    # 5. Edge-preserving bilateral filtering
    ct = edge_preserving_bilateral_filter(ct, new_spacing)

    # 6. Light masking (Gaussian σ=0.5mm)
    ct = light_gaussian_smoothing(ct, new_spacing)

    # 7. Robust z-score normalization using 5th–95th percentile
    ct = z_score_normalization(ct)

    # 8. Data augmentation (only during training)
    if apply_augmentation and label_resampled is not None:
        ct, label_resampled = random_rotation_3d(ct, label_resampled)
        ct = random_intensity_augmentation(ct)

    # Final shape
    print(f"Preprocessed shape: {ct.shape}, spacing: {new_spacing}")

    # Save preprocessed volume
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

        # Save CT
        ct_out = sitk.GetImageFromArray(ct)
        ct_out.CopyInformation(ct_itk_resampled)
        sitk.WriteImage(ct_out, os.path.join(save_dir, "ct_preprocessed.nii.gz"))

        if label_resampled is not None:
            label_out = sitk.GetImageFromArray(label_resampled.astype(np.uint8))
            label_out.CopyInformation(ct_itk_resampled)
            sitk.WriteImage(label_out, os.path.join(save_dir, "label_preprocessed.nii.gz"))

    return ct, label_resampled, new_spacing

# ======================== BATCH PROCESSING EXAMPLE ========================
if __name__ == "__main__":
    # Example for LIDC-IDRI
    lidc_ct_dir = "path/to/LIDC-IDRI/CT_scans/"
    lidc_label_dir = "path/to/LIDC-IDRI/Annotations/"

    # Example for LNDb
    lndb_ct_dir = "path/to/LNDb/CT/"
    lndb_label_dir = "path/to/LNDb/masks/"

    save_root = "preprocessed_05mm/"

    all_ct_paths = []  # fill your list

    for ct_path in tqdm(all_ct_paths):
        case_id = os.path.basename(ct_path).split('.')[0]
        label_path = os.path.join(lidc_label_dir, f"{case_id}_mask.nii.gz")

        save_dir = os.path.join(save_root, case_id)
        preprocess_lidc_lndb_scan(
            ct_path=ct_path,
            label_path=label_path if os.path.exists(label_path) else None,
            save_dir=save_dir,
            apply_augmentation=False  # set True only during training
        )