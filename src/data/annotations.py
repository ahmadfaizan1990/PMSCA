"""LIDC XML rasterization and explicit reader consensus.

Reader-to-lesion matching is an annotation decision: the manifest supplies
groups of `reader_index:noduleID`. Nearby lesions are never auto-merged.
Already-rasterized LIDC/LNDb label maps are supported by preprocess.py.
"""

import xml.etree.ElementTree as ET

import numpy as np
from skimage.draw import polygon


def consensus_mask(masks, threshold=0.5):
    if not masks or not 0 < threshold <= 1:
        raise ValueError("Consensus needs at least one mask and a threshold in (0,1]")
    shapes = {np.asarray(m).shape for m in masks}
    if len(shapes) != 1:
        raise ValueError("Reader masks must be on the same physical grid")
    votes = np.zeros_like(np.asarray(masks[0]), dtype=np.float32)
    for mask in masks:
        votes += np.asarray(mask, dtype=bool)
    return votes / len(masks) >= threshold


def read_lidc_xml(xml_path, reference, sop_to_slice=None):
    """Return full-grid masks keyed by zero-based reader and nodule ID.

    Pixel contour coordinates are X,Y. Axial imageZposition is matched in
    LPS physical millimetres; oblique images require a SOP UID mapping.
    Non-nodules and centroid-only lesions are intentionally not rasterized.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for node in root.iter():
        node.tag = node.tag.split("}")[-1]
    shape = tuple(reversed(reference.GetSize()))
    z_positions = np.array([reference.TransformIndexToPhysicalPoint((0, 0, z))[2]
                            for z in range(shape[0])])
    dz = abs(reference.GetDirection()[8] * reference.GetSpacing()[2])
    masks = {}
    for reader_index, session in enumerate(root.findall(".//readingSession")):
        for nodule in session.findall("unblindedReadNodule"):
            nodule_id = nodule.findtext("noduleID")
            if not nodule_id:
                raise ValueError("LIDC nodule without noduleID")
            mask = np.zeros(shape, dtype=bool)
            exclusions = np.zeros(shape, dtype=bool)
            for roi in nodule.findall("roi"):
                coords = [(float(e.findtext("xCoord")), float(e.findtext("yCoord")))
                          for e in roi.findall("edgeMap")]
                if len(coords) < 3:
                    continue
                sop = roi.findtext("imageSOP_UID")
                if sop_to_slice is not None:
                    if sop not in sop_to_slice:
                        raise ValueError(f"XML SOP Instance UID absent from CT series: {sop}")
                    z = sop_to_slice[sop]
                else:
                    if dz < 1e-5:
                        raise ValueError("Oblique LIDC geometry requires SOP UID to slice mapping")
                    position = float(roi.findtext("imageZposition"))
                    z = int(np.argmin(np.abs(z_positions-position)))
                    if abs(z_positions[z]-position) > max(0.01, dz*0.51):
                        raise ValueError("XML contour plane does not match the CT geometry")
                xy = np.array(coords)
                rr, cc = polygon(xy[:, 1], xy[:, 0], shape=shape[1:])
                included = roi.findtext("inclusion", "TRUE").strip().upper() == "TRUE"
                if included:
                    mask[z, rr, cc] = True
                else:
                    exclusions[z, rr, cc] = True
            mask &= ~exclusions
            if mask.any():
                key = f"{reader_index}:{nodule_id}"
                if key in masks:
                    raise ValueError(f"Duplicate XML annotation ID {key}")
                masks[key] = mask
    if not masks:
        raise ValueError("No contour-based nodule annotations found in XML")
    return masks
