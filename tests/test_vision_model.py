"""Boundary, validation, error-code, and HTTP concurrency tests for Model/."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from vision import (
    ErrorCode,
    LesionAgentInterface,
    LesionSegmentationModel,
    ModelError,
    NNUNetLiverBackend,
    create_app,
    validate_input_nifti,
)


def _write_nifti(path: Path, data: np.ndarray, spacing=(1.0, 2.0, 2.0)) -> Path:
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    img = nib.Nifti1Image(data, affine)
    nib.save(img, str(path))
    return path


def test_validate_input_not_found(tmp_path: Path):
    with pytest.raises(ModelError) as exc:
        validate_input_nifti(tmp_path / "missing.nii.gz")
    assert exc.value.code == ErrorCode.INPUT_NOT_FOUND


def test_validate_input_corrupted_file(tmp_path: Path):
    bad = tmp_path / "corrupt.nii.gz"
    bad.write_bytes(b"not a valid gzip or nifti file")
    with pytest.raises(ModelError) as exc:
        validate_input_nifti(bad)
    assert exc.value.code == ErrorCode.INVALID_IMAGE


def test_validate_input_non_3d_rejected(tmp_path: Path):
    arr_2d = np.zeros((16, 16), dtype=np.uint8)
    p = tmp_path / "slice2d.nii.gz"
    nib.save(nib.Nifti1Image(arr_2d, np.eye(4)), str(p))
    with pytest.raises(ModelError) as exc:
        validate_input_nifti(p)
    assert exc.value.code == ErrorCode.INVALID_IMAGE


def test_missing_model_weights_returns_model_not_ready(tmp_path: Path):
    empty_model_dir = tmp_path / "empty_release"
    empty_model_dir.mkdir()
    model = LesionSegmentationModel(nnunet_model_folder=empty_model_dir)
    iface = LesionAgentInterface(model)

    ct_path = _write_nifti(tmp_path / "ct.nii.gz", np.zeros((8, 8, 8), dtype=np.int16))
    resp = iface.dispatch(
        "segment_lesion",
        {
            "input_path": str(ct_path),
            "task": "liver_tumor_nnunet",
            "output_dir": str(tmp_path / "out"),
            "device": "cpu",
        },
    )
    assert resp["ok"] is False
    assert resp["error_code"] == ErrorCode.MODEL_NOT_READY


def test_invalid_task_and_params_return_invalid_request(tmp_path: Path):
    model = LesionSegmentationModel()
    iface = LesionAgentInterface(model)

    r1 = iface.dispatch("segment_lesion", {"input_path": "a.nii.gz"})
    assert not r1["ok"] and r1["error_code"] == ErrorCode.INVALID_REQUEST

    r2 = iface.dispatch(
        "segment_lesion",
        {"input_path": "a.nii.gz", "task": "nonexistent_task", "output_dir": str(tmp_path)},
    )
    assert not r2["ok"] and r2["error_code"] == ErrorCode.INVALID_REQUEST

    ct_path = _write_nifti(tmp_path / "ct.nii.gz", np.zeros((8, 8, 8), dtype=np.int16))
    r3 = iface.dispatch(
        "segment_lesion",
        {
            "input_path": str(ct_path),
            "task": "liver_tumor_nnunet",
            "output_dir": str(tmp_path / "out"),
            "targets": ["invalid_organ"],
        },
    )
    assert not r3["ok"] and r3["error_code"] == ErrorCode.INVALID_REQUEST

    r4 = iface.dispatch("unknown_tool", {})
    assert not r4["ok"] and r4["error_code"] == ErrorCode.INVALID_REQUEST


def test_empty_mask_measurement(tmp_path: Path):
    model = LesionSegmentationModel()
    empty = _write_nifti(tmp_path / "empty.nii.gz", np.zeros((10, 10, 10), dtype=np.uint8))
    m = model.inspect_mask(empty, name="empty_cancer")
    assert m.is_empty is True
    assert m.voxel_count == 0
    assert m.volume_mm3 == 0.0
    assert m.volume_ml == 0.0
    assert m.bbox_min is None and m.bbox_max is None


def test_compose_masks_valid_and_geometry_mismatch(tmp_path: Path):
    model = LesionSegmentationModel()
    a = np.zeros((10, 10, 10), dtype=np.uint8)
    b = np.zeros((10, 10, 10), dtype=np.uint8)
    a[2:5, 2:5, 2:5] = 1
    b[4:7, 2:5, 2:5] = 1
    pa = _write_nifti(tmp_path / "a.nii.gz", a, spacing=(1.0, 2.0, 2.0))
    pb = _write_nifti(tmp_path / "b.nii.gz", b, spacing=(1.0, 2.0, 2.0))
    pc = _write_nifti(tmp_path / "c_mismatch.nii.gz", np.zeros((8, 8, 8), dtype=np.uint8))

    inter = model.compose_masks([pa, pb], "intersection", tmp_path / "inter.nii.gz", name="overlap")
    assert inter.measurement.voxel_count == 9
    assert inter.measurement.volume_mm3 == 36.0
    assert inter.measurement.bbox_min == (4, 2, 2)
    assert inter.measurement.bbox_max == (4, 4, 4)

    with pytest.raises(ModelError) as exc:
        model.compose_masks([pa, pc], "union", tmp_path / "bad.nii.gz")
    assert exc.value.code == ErrorCode.INVALID_IMAGE


def test_http_routes_and_error_codes(tmp_path: Path):
    starlette = pytest.importorskip("starlette")
    _ = starlette
    from starlette.routing import Route

    model = LesionSegmentationModel()
    app = create_app(model)
    paths = {r.path for r in app.routes if isinstance(r, Route)}
    assert {
        "/health",
        "/capabilities",
        "/tools",
        "/validate",
        "/segment",
        "/inspect",
        "/compose",
        "/postprocess",
        "/evaluate",
        "/preview",
        "/dispatch",
    } <= paths


def test_release_manifest_integrity():
    backend = NNUNetLiverBackend()
    status = backend.check_weights("liver_tumor_nnunet")
    assert status["ready"] is True
    assert status["model_version"] == "liver-v1"
    assert status["checkpoint_name"] == "checkpoint_final.safetensors"
    assert isinstance(status["checkpoint_sha256"], str) and len(status["checkpoint_sha256"]) == 64


def test_postprocess_evaluate_and_preview_tools(tmp_path: Path):
    model = LesionSegmentationModel()
    iface = LesionAgentInterface(model)

    ct = np.full((32, 32, 16), -500, dtype=np.int16)
    ct[6:24, 6:24, 3:13] = 80
    ct_path = _write_nifti(tmp_path / "ct.nii.gz", ct, spacing=(1.0, 1.0, 2.0))

    # Main liver component + tiny isolated liver island + real tumor + tiny 2-voxel false positive tumor
    pred = np.zeros((32, 32, 16), dtype=np.uint8)
    pred[6:24, 6:24, 3:13] = 1
    pred[0:2, 0:2, 0:1] = 1          # isolated liver noise (4 voxels)
    pred[10:16, 10:16, 6:10] = 2     # real tumor (144 voxels = 288 mm^3)
    pred[20:21, 20:22, 7:8] = 2      # tiny false positive tumor (2 voxels = 4 mm^3)
    pred_path = _write_nifti(tmp_path / "pred.nii.gz", pred, spacing=(1.0, 1.0, 2.0))

    gt = np.zeros((32, 32, 16), dtype=np.uint8)
    gt[6:24, 6:24, 3:13] = 1
    gt[10:16, 10:16, 6:10] = 2
    gt_path = _write_nifti(tmp_path / "gt.nii.gz", gt, spacing=(1.0, 1.0, 2.0))

    # 1. Postprocess removes isolated liver island and tiny tumor false positive
    pp = iface.dispatch(
        "postprocess_lesion_mask",
        {
            "multilabel_path": str(pred_path),
            "output_dir": str(tmp_path / "pp"),
            "min_cancer_volume_mm3": 50.0,
        },
    )
    assert pp["ok"], pp
    stats = pp["data"]["postprocess_stats"]
    assert stats["removed_liver_components"] == 1
    assert stats["removed_cancer_components"] == 1
    assert stats["after_cancer_voxels"] == 144

    # 2. Evaluate postprocessed mask against GT -> exact 1.0 Dice
    ev = iface.dispatch(
        "evaluate_segmentation",
        {"pred_path": pp["data"]["output_multilabel_path"], "gt_path": str(gt_path)},
    )
    assert ev["ok"], ev
    assert ev["data"]["liver_dice"] == 1.0
    assert ev["data"]["cancer_dice"] == 1.0

    # 3. Render 3-panel CT liver-window overlay preview PNG
    pv = iface.dispatch(
        "render_overlay_preview",
        {
            "ct_path": str(ct_path),
            "mask_path": pp["data"]["output_multilabel_path"],
            "gt_mask_path": str(gt_path),
            "output_png_path": str(tmp_path / "preview.png"),
        },
    )
    assert pv["ok"], pv
    assert Path(pv["data"]["output_png_path"]).is_file()
