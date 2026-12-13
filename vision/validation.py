"""Standalone input and output NIfTI validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from .errors import ErrorCode, ModelError
from .schemas import ImageValidationResult


def validate_input_nifti(input_path: str | Path) -> ImageValidationResult:
    """Validate that an input path is a readable, spatially valid 3D NIfTI volume."""
    if not isinstance(input_path, (str, Path)) or not str(input_path).strip():
        raise ModelError(
            ErrorCode.INVALID_REQUEST,
            "input_path must be a non-empty file path string.",
            status_code=400,
        )

    path = Path(input_path).expanduser().resolve()
    if not path.exists():
        raise ModelError(
            ErrorCode.INPUT_NOT_FOUND,
            f"Input file does not exist: {path}",
            status_code=404,
            details={"input_path": str(path)},
        )
    if not path.is_file():
        raise ModelError(
            ErrorCode.INVALID_IMAGE,
            f"Input path is not a regular file: {path}",
            status_code=400,
            details={"input_path": str(path)},
        )
    if not (path.name.endswith(".nii") or path.name.endswith(".nii.gz")):
        raise ModelError(
            ErrorCode.INVALID_IMAGE,
            f"Unsupported image extension for '{path.name}'. Expected .nii or .nii.gz.",
            status_code=400,
            details={"input_path": str(path)},
        )

    try:
        img = nib.load(str(path))
        shape = tuple(int(v) for v in img.shape)
        affine = np.asarray(img.affine, dtype=np.float64)
        zooms = tuple(float(v) for v in img.header.get_zooms()[:3])
        dtype = str(img.get_data_dtype())
        # Trigger a minimal header/data readability check without copying huge arrays unnecessarily
        _ = img.dataobj.dtype
    except Exception as exc:
        raise ModelError(
            ErrorCode.INVALID_IMAGE,
            f"Failed to read NIfTI image '{path.name}': {exc}",
            status_code=400,
            details={"input_path": str(path)},
        ) from exc

    if len(shape) != 3 or any(dim <= 0 for dim in shape):
        raise ModelError(
            ErrorCode.INVALID_IMAGE,
            f"Expected a 3D NIfTI volume with positive dimensions, got shape {shape}.",
            status_code=400,
            details={"input_path": str(path), "shape": list(shape)},
        )

    if len(zooms) != 3 or any((not np.isfinite(z)) or z <= 0 for z in zooms):
        raise ModelError(
            ErrorCode.INVALID_IMAGE,
            f"Invalid voxel spacing in NIfTI header: {zooms}.",
            status_code=400,
            details={"input_path": str(path), "voxel_spacing_mm": list(zooms)},
        )

    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
        raise ModelError(
            ErrorCode.INVALID_IMAGE,
            "Invalid affine matrix in NIfTI header (must be finite 4x4).",
            status_code=400,
            details={"input_path": str(path)},
        )
    det = float(np.linalg.det(affine[:3, :3]))
    if not np.isfinite(det) or abs(det) < 1e-12:
        raise ModelError(
            ErrorCode.INVALID_IMAGE,
            "Singular or degenerate affine matrix in NIfTI header.",
            status_code=400,
            details={"input_path": str(path), "affine_det": det},
        )

    return ImageValidationResult(
        valid=True,
        input_path=str(path),
        shape=shape,
        voxel_spacing_mm=zooms,
        affine=affine.tolist(),
        dtype=dtype,
        size_bytes=path.stat().st_size,
    )


def validate_output_nifti(
    input_meta: ImageValidationResult,
    output_path: str | Path,
    *,
    allowed_labels: set[int] = frozenset({0, 1, 2}),
) -> tuple[nib.Nifti1Image, np.ndarray, list[int]]:
    """Validate that a generated segmentation mask matches input geometry and label set."""
    path = Path(output_path).expanduser().resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise ModelError(
            ErrorCode.OUTPUT_VALIDATION_FAILED,
            f"Expected output mask file was not created or is empty: {path}",
            status_code=500,
            details={"output_path": str(path)},
        )

    try:
        out_img = nib.load(str(path))
        out_data = np.asarray(out_img.dataobj)
        out_shape = tuple(int(v) for v in out_data.shape)
        out_affine = np.asarray(out_img.affine, dtype=np.float64)
        out_spacing = tuple(float(v) for v in out_img.header.get_zooms()[:3])
    except Exception as exc:
        raise ModelError(
            ErrorCode.OUTPUT_VALIDATION_FAILED,
            f"Generated output mask cannot be read: {exc}",
            status_code=500,
            details={"output_path": str(path)},
        ) from exc

    if out_shape != input_meta.shape:
        raise ModelError(
            ErrorCode.OUTPUT_VALIDATION_FAILED,
            f"Output shape {out_shape} does not match input shape {input_meta.shape}.",
            status_code=500,
            details={"expected_shape": list(input_meta.shape), "actual_shape": list(out_shape)},
        )

    expected_affine = np.asarray(input_meta.affine, dtype=np.float64)
    if not np.allclose(out_affine, expected_affine, rtol=1e-4, atol=1e-3):
        raise ModelError(
            ErrorCode.OUTPUT_VALIDATION_FAILED,
            "Output affine matrix does not match input affine.",
            status_code=500,
            details={"output_path": str(path)},
        )

    if not np.allclose(out_spacing, input_meta.voxel_spacing_mm, rtol=1e-4, atol=1e-4):
        raise ModelError(
            ErrorCode.OUTPUT_VALIDATION_FAILED,
            f"Output spacing {out_spacing} does not match input spacing {input_meta.voxel_spacing_mm}.",
            status_code=500,
            details={
                "expected_spacing": list(input_meta.voxel_spacing_mm),
                "actual_spacing": list(out_spacing),
            },
        )

    unique_raw = np.unique(out_data)
    if np.issubdtype(out_data.dtype, np.floating) and not np.allclose(
        unique_raw, np.round(unique_raw)
    ):
        raise ModelError(
            ErrorCode.OUTPUT_VALIDATION_FAILED,
            "Output mask contains non-integer label values.",
            status_code=500,
            details={"output_path": str(path)},
        )

    unique_labels = [int(v) for v in np.round(unique_raw).astype(int)]
    unexpected = sorted(set(unique_labels) - set(allowed_labels))
    if unexpected:
        raise ModelError(
            ErrorCode.OUTPUT_VALIDATION_FAILED,
            f"Output mask contains unexpected labels {unexpected}; allowed: {sorted(allowed_labels)}.",
            status_code=500,
            details={"unexpected_labels": unexpected, "allowed_labels": sorted(allowed_labels)},
        )

    return out_img, np.round(out_data).astype(np.uint8), unique_labels


def check_geometry_match(img_a: nib.Nifti1Image, img_b: nib.Nifti1Image) -> tuple[bool, dict[str, Any]]:
    """Compare shape, affine, and voxel spacing of two NIfTI images."""
    shape_a = tuple(int(v) for v in img_a.shape)
    shape_b = tuple(int(v) for v in img_b.shape)
    spacing_a = tuple(float(v) for v in img_a.header.get_zooms()[:3])
    spacing_b = tuple(float(v) for v in img_b.header.get_zooms()[:3])
    affine_ok = bool(np.allclose(img_a.affine, img_b.affine, rtol=1e-4, atol=1e-3))
    spacing_ok = bool(np.allclose(spacing_a, spacing_b, rtol=1e-4, atol=1e-4))
    shape_ok = shape_a == shape_b
    return (shape_ok and affine_ok and spacing_ok), {
        "shape_match": shape_ok,
        "affine_match": affine_ok,
        "spacing_match": spacing_ok,
        "shape_a": list(shape_a),
        "shape_b": list(shape_b),
        "spacing_a": list(spacing_a),
        "spacing_b": list(spacing_b),
    }
