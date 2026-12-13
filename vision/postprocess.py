"""Anatomical prior & connected-component postprocessing for CT liver/cancer masks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from .errors import ErrorCode, ModelError
from .lesion_model import _save_binary_nifti, measure_binary_mask
from .validation import validate_input_nifti


def apply_liver_cancer_postprocess_array(
    seg_data: np.ndarray,
    spacing_mm: tuple[float, float, float],
    *,
    keep_largest_liver_cc: bool = True,
    clip_cancer_to_liver: bool = True,
    min_cancer_volume_mm3: float = 50.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply 3D connected-component and anatomical-prior postprocessing on a {0,1,2} array."""
    if min_cancer_volume_mm3 < 0:
        raise ModelError(
            ErrorCode.INVALID_REQUEST,
            "min_cancer_volume_mm3 must be >= 0.",
            status_code=400,
        )

    voxel_vol_mm3 = float(np.prod(spacing_mm[:3]))
    raw = np.round(seg_data).astype(np.uint8)
    raw_liver = raw >= 1
    raw_cancer = raw == 2

    # 1. Keep largest 3D connected component for whole liver (removes isolated false-positive islands)
    removed_liver_cc = 0
    if keep_largest_liver_cc and np.any(raw_liver):
        labeled_liver, num_liver = ndimage.label(raw_liver)
        if num_liver > 1:
            sizes = ndimage.sum(raw_liver, labeled_liver, index=np.arange(1, num_liver + 1))
            largest_idx = int(np.argmax(sizes)) + 1
            clean_liver = labeled_liver == largest_idx
            removed_liver_cc = num_liver - 1
        else:
            clean_liver = raw_liver.copy()
    else:
        clean_liver = raw_liver.copy()

    # 2. Enforce anatomical containment: liver cancer must lie inside the whole liver mask
    clean_cancer = (raw_cancer & clean_liver) if clip_cancer_to_liver else raw_cancer.copy()

    # 3. Filter tiny isolated cancer connected components below physical volume threshold
    removed_cancer_cc = 0
    removed_cancer_voxels = 0
    if min_cancer_volume_mm3 > 0 and np.any(clean_cancer):
        labeled_cancer, num_cancer = ndimage.label(clean_cancer)
        kept = np.zeros_like(clean_cancer, dtype=bool)
        for comp_id in range(1, num_cancer + 1):
            comp_mask = labeled_cancer == comp_id
            comp_vox = int(np.count_nonzero(comp_mask))
            if comp_vox * voxel_vol_mm3 >= min_cancer_volume_mm3:
                kept |= comp_mask
            else:
                removed_cancer_cc += 1
                removed_cancer_voxels += comp_vox
        clean_cancer = kept

    # Reconstruct clean multilabel mask: 0=background, 1=liver parenchyma, 2=cancer
    out = np.zeros_like(raw, dtype=np.uint8)
    out[clean_liver] = 1
    out[clean_cancer] = 2

    stats = {
        "keep_largest_liver_cc": keep_largest_liver_cc,
        "clip_cancer_to_liver": clip_cancer_to_liver,
        "min_cancer_volume_mm3": float(min_cancer_volume_mm3),
        "removed_liver_components": int(removed_liver_cc),
        "removed_cancer_components": int(removed_cancer_cc),
        "removed_cancer_voxels": int(removed_cancer_voxels),
        "removed_cancer_volume_ml": round((removed_cancer_voxels * voxel_vol_mm3) / 1000.0, 4),
        "before_liver_voxels": int(np.count_nonzero(raw_liver)),
        "after_liver_voxels": int(np.count_nonzero(clean_liver)),
        "before_cancer_voxels": int(np.count_nonzero(raw_cancer)),
        "after_cancer_voxels": int(np.count_nonzero(clean_cancer)),
    }
    return out, stats


def postprocess_multilabel_nifti(
    multilabel_path: str | Path,
    output_dir: str | Path,
    *,
    keep_largest_liver_cc: bool = True,
    clip_cancer_to_liver: bool = True,
    min_cancer_volume_mm3: float = 50.0,
) -> dict[str, Any]:
    """Run postprocessing on a {0,1,2} multilabel NIfTI mask and save cleaned outputs."""
    meta = validate_input_nifti(multilabel_path)
    img = nib.load(meta.input_path)
    data = np.asarray(img.dataobj)

    unique_labels = {int(v) for v in np.unique(np.round(data))}
    if not unique_labels <= {0, 1, 2}:
        raise ModelError(
            ErrorCode.INVALID_IMAGE,
            f"Expected multilabel mask containing only {{0, 1, 2}}, got {sorted(unique_labels)}.",
            status_code=400,
        )

    cleaned, stats = apply_liver_cancer_postprocess_array(
        data,
        meta.voxel_spacing_mm,
        keep_largest_liver_cc=keep_largest_liver_cc,
        clip_cancer_to_liver=clip_cancer_to_liver,
        min_cancer_volume_mm3=min_cancer_volume_mm3,
    )

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(meta.input_path).name
    if stem.endswith(".nii.gz"):
        stem = stem[:-7]
    elif stem.endswith(".nii"):
        stem = stem[:-4]

    out_multilabel = out_dir / f"{stem}_postprocessed.nii.gz"
    out_liver = out_dir / f"{stem}_postprocessed__liver.nii.gz"
    out_cancer = out_dir / f"{stem}_postprocessed__cancer.nii.gz"

    header = img.header.copy()
    header.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(cleaned, img.affine, header), str(out_multilabel))
    _save_binary_nifti(cleaned >= 1, img, out_liver)
    _save_binary_nifti(cleaned == 2, img, out_cancer)

    liver_m = measure_binary_mask(
        cleaned >= 1,
        meta.voxel_spacing_mm,
        name="liver",
        label_id=1,
        mask_path=str(out_liver),
    )
    cancer_m = measure_binary_mask(
        cleaned == 2,
        meta.voxel_spacing_mm,
        name="cancer",
        label_id=2,
        mask_path=str(out_cancer),
    )

    return {
        "input_mask_path": meta.input_path,
        "output_multilabel_path": str(out_multilabel),
        "regions": [liver_m.to_dict(), cancer_m.to_dict()],
        "postprocess_stats": stats,
    }
