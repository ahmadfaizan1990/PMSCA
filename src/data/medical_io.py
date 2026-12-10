"""Physical-coordinate medical image I/O. Arrays are Z,Y,X; ITK is X,Y,Z."""

from pathlib import Path

import numpy as np
import SimpleITK as sitk


def read_volume(path, series_uid=None):
    path = Path(path)
    if path.is_dir():
        ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path)) or []
        if series_uid is None:
            if len(ids) != 1:
                raise ValueError(f"{path}: expected one DICOM series; specify series_uid, found {len(ids)}")
            series_uid = ids[0]
        if series_uid not in ids:
            raise ValueError(f"Unknown DICOM series UID {series_uid}")
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path), series_uid)
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(files)
        result = reader.Execute()  # GDCM applies DICOM rescale slope/intercept (HU).
    else:
        result = sitk.ReadImage(str(path))
    if result.GetDimension() != 3 or result.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"{path}: expected a scalar 3D volume")
    if min(result.GetSpacing()) <= 0:
        raise ValueError("Image spacing must be positive")
    return result


def dicom_sop_to_slice(path, series_uid=None):
    """Map LIDC contour SOP UIDs using the same slice order as CT loading."""
    path = Path(path)
    if not path.is_dir():
        return None
    ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path)) or []
    if series_uid is None:
        if len(ids) != 1:
            raise ValueError("Specify series_uid when a directory contains multiple series")
        series_uid = ids[0]
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path), series_uid)
    mapping = {}
    for index, file in enumerate(files):
        reader = sitk.ImageFileReader()
        reader.SetFileName(file)
        reader.ReadImageInformation()
        if not reader.HasMetaDataKey("0008|0018"):
            raise ValueError("DICOM slice has no SOP Instance UID")
        uid = reader.GetMetaData("0008|0018").strip()
        if uid in mapping:
            raise ValueError("Duplicate DICOM SOP Instance UID")
        mapping[uid] = index
    return mapping


def resample_isotropic(image, spacing_zyx=(0.5, 0.5, 0.5), is_label=False):
    spacing = tuple(float(v) for v in reversed(spacing_zyx))
    # Preserve origin and orientation and cover all input voxel centres.
    size = [int(np.ceil((n-1)*s/t)) + 1
            for n, s, t in zip(image.GetSize(), image.GetSpacing(), spacing, strict=True)]
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(size)
    resampler.SetOutputSpacing(spacing)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0 if is_label else -1000)
    resampler.SetOutputPixelType(sitk.sitkUInt8 if is_label else sitk.sitkFloat32)
    return resampler.Execute(image)


def align_to_reference(image, reference, is_label=True):
    return sitk.Resample(image, reference, sitk.Transform(),
                         sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear,
                         0.0, sitk.sitkUInt8 if is_label else sitk.sitkFloat32)


def image_from_array(array, reference):
    image = sitk.GetImageFromArray(np.asarray(array))
    if image.GetSize() != reference.GetSize():
        raise ValueError("Array shape does not match reference geometry")
    image.CopyInformation(reference)
    return image


def restore_prediction(array, processed_reference, original_reference, is_label=False):
    """Map probabilities linearly or labels with nearest neighbours to input geometry."""
    return align_to_reference(image_from_array(array, processed_reference), original_reference,
                              is_label=is_label)
