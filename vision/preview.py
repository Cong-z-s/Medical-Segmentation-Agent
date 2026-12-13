"""Headless CT liver-window axial overlay preview renderer (PNG, no GUI required)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw

from .errors import ErrorCode, ModelError
from .validation import check_geometry_match, validate_input_nifti


def _apply_ct_window(slice_2d: np.ndarray, window_width: float, window_level: float) -> np.ndarray:
    low = window_level - window_width / 2.0
    high = window_level + window_width / 2.0
    clipped = np.clip(slice_2d.astype(np.float32), low, high)
    norm = (clipped - low) / max(high - low, 1e-6)
    return np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)


def _overlay_mask(gray_u8: np.ndarray, mask_2d: np.ndarray) -> np.ndarray:
    rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32)
    liver = mask_2d >= 1
    cancer = mask_2d == 2
    # Semi-transparent green for whole liver, bright red for cancer
    rgb[liver] = rgb[liver] * 0.65 + np.array([0.0, 210.0, 80.0], dtype=np.float32) * 0.35
    rgb[cancer] = rgb[cancer] * 0.35 + np.array([255.0, 45.0, 45.0], dtype=np.float32) * 0.65
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _select_slice_index(pred_3d: np.ndarray, gt_3d: np.ndarray | None = None) -> tuple[int, str]:
    cancer_counts = np.count_nonzero(pred_3d == 2, axis=(0, 1))
    if gt_3d is not None:
        gt_cancer_counts = np.count_nonzero(gt_3d == 2, axis=(0, 1))
        combined = cancer_counts + gt_cancer_counts
        if int(combined.max()) > 0:
            return int(np.argmax(combined)), "max_cancer_slice"
    if int(cancer_counts.max()) > 0:
        return int(np.argmax(cancer_counts)), "max_pred_cancer_slice"

    liver_counts = np.count_nonzero(pred_3d >= 1, axis=(0, 1))
    if int(liver_counts.max()) > 0:
        return int(np.argmax(liver_counts)), "max_liver_slice"
    return pred_3d.shape[2] // 2, "middle_slice"


def render_overlay_preview(
    ct_path: str | Path,
    mask_path: str | Path,
    output_png_path: str | Path,
    *,
    gt_mask_path: str | Path | None = None,
    slice_index: int | None = None,
    window_width: float = 150.0,
    window_level: float = 50.0,
) -> dict[str, Any]:
    """Render side-by-side axial CT liver-window & segmentation overlay preview PNG."""
    ct_meta = validate_input_nifti(ct_path)
    mask_meta = validate_input_nifti(mask_path)

    ct_img = nib.load(ct_meta.input_path)
    mask_img = nib.load(mask_meta.input_path)
    ok, geom = check_geometry_match(ct_img, mask_img)
    if not ok:
        raise ModelError(
            ErrorCode.INVALID_IMAGE,
            "CT image and mask do not share the same spatial geometry.",
            status_code=400,
            details=geom,
        )

    ct_data = np.asarray(ct_img.dataobj)
    pred_data = np.round(np.asarray(mask_img.dataobj)).astype(np.uint8)
    gt_data = None
    if gt_mask_path is not None:
        gt_meta = validate_input_nifti(gt_mask_path)
        gt_img = nib.load(gt_meta.input_path)
        ok_gt, geom_gt = check_geometry_match(ct_img, gt_img)
        if not ok_gt:
            raise ModelError(
                ErrorCode.INVALID_IMAGE,
                "CT image and ground-truth mask do not share the same spatial geometry.",
                status_code=400,
                details=geom_gt,
            )
        gt_data = np.round(np.asarray(gt_img.dataobj)).astype(np.uint8)

    num_slices = ct_data.shape[2]
    if slice_index is None:
        z, reason = _select_slice_index(pred_data, gt_data)
    else:
        if not isinstance(slice_index, int) or not (0 <= slice_index < num_slices):
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                f"slice_index must be an integer in [0, {num_slices - 1}].",
                status_code=400,
            )
        z, reason = slice_index, "user_specified"

    # Rotate 90 deg for standard radiological axial display
    ct_slice = np.rot90(ct_data[:, :, z])
    pred_slice = np.rot90(pred_data[:, :, z])
    gray = _apply_ct_window(ct_slice, window_width, window_level)

    panels: list[tuple[str, np.ndarray]] = [
        (f"CT Liver Window (W={int(window_width)}, L={int(window_level)}) | z={z}", np.stack([gray, gray, gray], axis=-1)),
    ]
    if gt_data is not None:
        gt_slice = np.rot90(gt_data[:, :, z])
        panels.append(("Ground Truth (Green=Liver, Red=Cancer)", _overlay_mask(gray, gt_slice)))
    panels.append(("Prediction (Green=Liver, Red=Cancer)", _overlay_mask(gray, pred_slice)))

    header_h = 28
    h, w = gray.shape
    canvas = Image.new("RGB", (w * len(panels), h + header_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, arr) in enumerate(panels):
        x0 = idx * w
        canvas.paste(Image.fromarray(arr), (x0, header_h))
        draw.text((x0 + 8, 7), title, fill=(240, 240, 240))

    out_path = Path(output_png_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))

    return {
        "output_png_path": str(out_path),
        "slice_index": z,
        "slice_selection": reason,
        "total_slices": num_slices,
        "window_width": window_width,
        "window_level": window_level,
        "panels": [title for title, _ in panels],
    }
