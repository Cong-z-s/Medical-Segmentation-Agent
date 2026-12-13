"""Core CT lesion segmentation engine with pluggable backends and strict validation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from .errors import ErrorCode, ModelError
from .registry import (
    BUILTIN_TOTALSEG_LESION_SPECS,
    BaseLesionBackend,
    LesionTaskRegistry,
    resolve_totalseg_weights_root,
)
from .schemas import (
    ComposeOperation,
    ComposeResult,
    ImageValidationResult,
    LesionTaskSpec,
    Modality,
    RegionMeasurement,
    SegmentationRequest,
    SegmentationResult,
)
from .validation import check_geometry_match, validate_input_nifti

# Model IDs (primary + crop dependency) per optional TotalSegmentator CT lesion task
_TOTALSEG_TASK_MODEL_IDS: dict[str, tuple[int, ...]] = {
    "lung_nodules": (913, 298),
    "liver_lesions": (591, 297),
    "kidney_cysts": (789, 298),
    "cerebral_bleed": (150, 298),
    "pleural_pericard_effusion": (315, 298),
}


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to 'gpu', 'mps', or 'cpu'."""
    normalized = (device or "auto").strip().lower()
    if normalized != "auto":
        if normalized == "cuda":
            return "gpu"
        return normalized
    try:
        import torch

        if torch.cuda.is_available():
            return "gpu"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def measure_binary_mask(
    mask: np.ndarray,
    spacing_mm: tuple[float, ...],
    *,
    name: str,
    label_id: int,
    mask_path: str,
) -> RegionMeasurement:
    """Compute voxel count, physical volume (mm^3 / mL), and inclusive 3D bounding box."""
    binary = mask > 0
    voxel_count = int(np.count_nonzero(binary))
    voxel_vol_mm3 = float(np.prod(spacing_mm[:3]))
    volume_mm3 = round(voxel_count * voxel_vol_mm3, 3)
    volume_ml = round(volume_mm3 / 1000.0, 4)
    if voxel_count == 0:
        return RegionMeasurement(
            name=name,
            label_id=label_id,
            mask_path=mask_path,
            voxel_count=0,
            volume_mm3=0.0,
            volume_ml=0.0,
            is_empty=True,
            bbox_min=None,
            bbox_max=None,
        )
    coords = np.argwhere(binary)
    bbox_min = tuple(int(v) for v in coords.min(axis=0)[:3])
    bbox_max = tuple(int(v) for v in coords.max(axis=0)[:3])
    return RegionMeasurement(
        name=name,
        label_id=label_id,
        mask_path=mask_path,
        voxel_count=voxel_count,
        volume_mm3=volume_mm3,
        volume_ml=volume_ml,
        is_empty=False,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
    )


def _save_binary_nifti(binary: np.ndarray, reference_img: nib.Nifti1Image, out_path: Path) -> Path:
    header = reference_img.header.copy()
    header.set_data_dtype(np.uint8)
    out_img = nib.Nifti1Image(binary.astype(np.uint8), reference_img.affine, header)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, str(out_path))
    return out_path


class TotalSegLesionBackend(BaseLesionBackend):
    """Optional TotalSegmentator (nnU-Net v2) backend for pretrained CT lesion tasks."""

    name = "totalsegmentator"

    def __init__(self, weights_root: str | Path | None = None) -> None:
        self._weights_root = resolve_totalseg_weights_root(weights_root)

    def supported_tasks(self) -> dict[str, LesionTaskSpec]:
        return dict(BUILTIN_TOTALSEG_LESION_SPECS)

    def _model_folder_ready(self, model_id: int) -> tuple[bool, str]:
        from totalsegmentator.map_tasks_config import TASK_ID_WEIGHTS_CONFIGS

        cfg = TASK_ID_WEIGHTS_CONFIGS[model_id]
        folder = self._weights_root / (cfg.get("rel_path") or "") / cfg["foldername"]
        if not folder.is_dir():
            return False, str(folder)
        checkpoints = list(folder.rglob("checkpoint_final.pth"))
        ready = any(ckpt.is_file() and ckpt.stat().st_size > 4096 for ckpt in checkpoints)
        return ready, str(folder)

    def check_weights(self, task: str) -> dict[str, Any]:
        if task not in _TOTALSEG_TASK_MODEL_IDS:
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                f"Unknown TotalSegmentator lesion task: {task}",
                status_code=400,
            )
        model_ids = _TOTALSEG_TASK_MODEL_IDS[task]
        missing: list[int] = []
        folders: dict[int, str] = {}
        for mid in model_ids:
            ready, folder = self._model_folder_ready(mid)
            folders[mid] = folder
            if not ready:
                missing.append(mid)
        return {
            "task": task,
            "ready": len(missing) == 0,
            "model_ids": list(model_ids),
            "missing_model_ids": missing,
            "weights_root": str(self._weights_root),
            "folders": {str(k): v for k, v in folders.items()},
        }

    def prepare_weights(self, task: str) -> dict[str, Any]:
        from totalsegmentator.libs import download_pretrained_weights

        status = self.check_weights(task)
        downloaded: list[int] = []
        for mid in status["missing_model_ids"]:
            download_pretrained_weights(mid)
            downloaded.append(mid)
        after = self.check_weights(task)
        after["downloaded_model_ids"] = downloaded
        return after

    def run(self, request: SegmentationRequest) -> SegmentationResult:
        from totalsegmentator.python_api import totalsegmentator

        spec = BUILTIN_TOTALSEG_LESION_SPECS[request.task]
        input_meta = validate_input_nifti(request.input_path)

        output_dir = Path(request.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        multilabel_path = output_dir / f"{request.task}_multilabel.nii.gz"

        label_name_to_id = {name: idx for idx, name in spec.labels.items()}
        if request.targets is None:
            selected_targets = list(spec.primary_lesion_labels)
        else:
            unknown = [t for t in request.targets if t not in label_name_to_id]
            if unknown:
                raise ModelError(
                    ErrorCode.INVALID_REQUEST,
                    f"Unsupported targets {unknown} for task '{request.task}'. Valid: {sorted(label_name_to_id)}.",
                    status_code=400,
                )
            selected_targets = list(dict.fromkeys(request.targets))

        device_used = resolve_device(request.device)
        start = time.perf_counter()
        try:
            totalsegmentator(
                input=input_meta.input_path,
                output=str(multilabel_path),
                ml=True,
                task=request.task,
                fast=request.fast,
                device=device_used,
                quiet=request.quiet,
            )
        except Exception as exc:
            raise ModelError(
                ErrorCode.INFERENCE_FAILED,
                f"TotalSegmentator inference failed: {exc}",
                status_code=500,
            ) from exc
        elapsed = round(time.perf_counter() - start, 3)

        if not multilabel_path.is_file():
            raise ModelError(
                ErrorCode.OUTPUT_VALIDATION_FAILED,
                f"TotalSegmentator finished without creating expected mask: {multilabel_path}",
                status_code=500,
            )

        seg_img = nib.load(str(multilabel_path))
        seg_data = np.asarray(seg_img.dataobj)
        spacing_mm = tuple(float(v) for v in seg_img.header.get_zooms()[:3])
        image_shape = tuple(int(v) for v in seg_data.shape)

        regions: list[RegionMeasurement] = []
        for target_name in selected_targets:
            label_id = label_name_to_id[target_name]
            binary = seg_data == label_id
            region_path = output_dir / f"{request.task}__{target_name}.nii.gz"
            _save_binary_nifti(binary, seg_img, region_path)
            regions.append(
                measure_binary_mask(
                    binary,
                    spacing_mm,
                    name=target_name,
                    label_id=label_id,
                    mask_path=str(region_path),
                )
            )

        warnings = [
            "Segmentation output indicates predicted class regions only and does not constitute a clinical diagnosis."
        ]
        if spec.requirements:
            warnings.extend(spec.requirements)

        return SegmentationResult(
            task=request.task,
            modality=spec.modality,
            backend=self.name,
            input_path=input_meta.input_path,
            output_dir=str(output_dir),
            multilabel_mask_path=str(multilabel_path),
            device_used=device_used,
            elapsed_seconds=elapsed,
            image_shape=image_shape,
            voxel_spacing_mm=spacing_mm,
            regions=regions,
            warnings=warnings,
            task_id=request.task_id,
        )


class LesionSegmentationModel:
    """Unified CT lesion segmentation engine.

    By default, only the fixed self-trained ``liver_tumor_nnunet`` (``liver-v1``)
    backend is enabled so no TotalSegmentator dependency is required.
    Pass ``enable_totalseg_builtin=True`` to also expose TotalSegmentator tasks.
    """

    def __init__(
        self,
        *,
        weights_root: str | Path | None = None,
        nnunet_model_folder: str | Path | None = None,
        enable_totalseg_builtin: bool = False,
        enable_nnunet_liver: bool = True,
    ) -> None:
        self.registry = LesionTaskRegistry()
        if enable_nnunet_liver:
            from .nnunet_backend import NNUNetLiverBackend

            self.registry.register_backend(NNUNetLiverBackend(model_folder=nnunet_model_folder))
        if enable_totalseg_builtin:
            self.registry.register_backend(TotalSegLesionBackend(weights_root=weights_root))

    def register_backend(self, backend: BaseLesionBackend, *, overwrite: bool = False) -> None:
        """Register an additional or custom lesion segmentation backend."""
        self.registry.register_backend(backend, overwrite=overwrite)

    def validate_input(self, input_path: str | Path) -> ImageValidationResult:
        """Validate a 3D NIfTI input image before launching inference."""
        return validate_input_nifti(input_path)

    def list_capabilities(
        self,
        modality: Modality | None = None,
        *,
        include_weight_status: bool = True,
    ) -> list[dict[str, Any]]:
        """List registered tasks, labels, and optional local weight readiness."""
        if modality is not None and modality not in {"CT", "MR"}:
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                f"Invalid modality '{modality}'. Expected 'CT' or 'MR'.",
                status_code=400,
            )
        items: list[dict[str, Any]] = []
        for spec in self.registry.list_specs(modality=modality):
            entry = spec.to_dict()
            if include_weight_status:
                _, backend = self.registry.get(spec.task)
                entry["weights"] = backend.check_weights(spec.task)
            items.append(entry)
        return items

    def prepare_weights(self, tasks: list[str] | None = None) -> list[dict[str, Any]]:
        """Check/prepare weights for specified tasks (or all registered tasks)."""
        target_tasks = tasks if tasks is not None else self.registry.task_names()
        results: list[dict[str, Any]] = []
        for task in target_tasks:
            try:
                _, backend = self.registry.get(task)
            except KeyError as exc:
                raise ModelError(ErrorCode.INVALID_REQUEST, str(exc), status_code=400) from exc
            results.append(backend.prepare_weights(task))
        return results

    def segment(
        self,
        input_path: str | Path,
        task: str = "liver_tumor_nnunet",
        output_dir: str | Path = "outputs",
        *,
        targets: list[str] | None = None,
        device: str = "auto",
        fast: bool = False,
        quiet: bool = True,
        task_id: str | None = None,
    ) -> SegmentationResult:
        """Run lesion segmentation for a given 3D CT NIfTI image."""
        if not isinstance(task, str) or not task.strip():
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                "task must be a non-empty task name string.",
                status_code=400,
            )
        try:
            _, backend = self.registry.get(task)
        except KeyError as exc:
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                str(exc),
                status_code=400,
                details={"available_tasks": self.registry.task_names()},
            ) from exc

        if task_id is not None and (not isinstance(task_id, str) or not task_id.strip()):
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                "task_id, when provided, must be a non-empty string.",
                status_code=400,
            )

        request = SegmentationRequest(
            input_path=str(input_path),
            task=task,
            output_dir=str(output_dir),
            targets=targets,
            device=device,
            fast=fast,
            quiet=quiet,
            task_id=task_id,
        )
        return backend.run(request)

    def inspect_mask(self, mask_path: str | Path, *, name: str | None = None) -> RegionMeasurement:
        """Inspect an existing 3D NIfTI mask file and return volume/voxel/bbox metrics."""
        meta = validate_input_nifti(mask_path)
        img = nib.load(meta.input_path)
        data = np.asarray(img.dataobj)
        spacing_mm = tuple(float(v) for v in img.header.get_zooms()[:3])
        return measure_binary_mask(
            data > 0,
            spacing_mm,
            name=name or Path(meta.input_path).stem.replace(".nii", ""),
            label_id=1,
            mask_path=meta.input_path,
        )

    def compose_masks(
        self,
        mask_paths: list[str | Path],
        operation: ComposeOperation,
        output_path: str | Path,
        *,
        name: str | None = None,
    ) -> ComposeResult:
        """Combine multiple geometry-aligned NIfTI masks via union/intersection/difference."""
        if not isinstance(mask_paths, list) or not mask_paths:
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                "mask_paths must be a non-empty list of NIfTI mask file paths.",
                status_code=400,
            )
        if operation not in {"union", "intersection", "difference"}:
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                f"Unsupported operation '{operation}'. Expected union, intersection, or difference.",
                status_code=400,
            )
        if not isinstance(output_path, (str, Path)) or not str(output_path).strip():
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                "output_path must be a non-empty file path.",
                status_code=400,
            )

        validated = [validate_input_nifti(p) for p in mask_paths]
        base_img = nib.load(validated[0].input_path)
        base_data = np.asarray(base_img.dataobj) > 0
        result_mask = base_data.copy()

        for other_meta in validated[1:]:
            other_img = nib.load(other_meta.input_path)
            ok, geom_details = check_geometry_match(base_img, other_img)
            if not ok:
                raise ModelError(
                    ErrorCode.INVALID_IMAGE,
                    f"Geometry mismatch between '{Path(validated[0].input_path).name}' "
                    f"and '{Path(other_meta.input_path).name}'.",
                    status_code=400,
                    details=geom_details,
                )
            other_data = np.asarray(other_img.dataobj) > 0
            if operation == "union":
                result_mask |= other_data
            elif operation == "intersection":
                result_mask &= other_data
            elif operation == "difference":
                result_mask &= ~other_data

        out_path = Path(output_path).expanduser().resolve()
        _save_binary_nifti(result_mask, base_img, out_path)
        spacing_mm = tuple(float(v) for v in base_img.header.get_zooms()[:3])
        region_name = name or out_path.stem.replace(".nii", "")
        measurement = measure_binary_mask(
            result_mask,
            spacing_mm,
            name=region_name,
            label_id=1,
            mask_path=str(out_path),
        )
        return ComposeResult(
            operation=operation,
            name=region_name,
            input_mask_paths=[v.input_path for v in validated],
            output_mask_path=str(out_path),
            measurement=measurement,
        )

    def postprocess_mask(
        self,
        multilabel_path: str | Path,
        output_dir: str | Path,
        *,
        keep_largest_liver_cc: bool = True,
        clip_cancer_to_liver: bool = True,
        min_cancer_volume_mm3: float = 50.0,
    ) -> dict[str, Any]:
        """Run anatomical-prior & connected-component postprocessing on a {0,1,2} mask."""
        from .postprocess import postprocess_multilabel_nifti

        return postprocess_multilabel_nifti(
            multilabel_path=multilabel_path,
            output_dir=output_dir,
            keep_largest_liver_cc=keep_largest_liver_cc,
            clip_cancer_to_liver=clip_cancer_to_liver,
            min_cancer_volume_mm3=min_cancer_volume_mm3,
        )

    def evaluate_case(self, pred_path: str | Path, gt_path: str | Path) -> dict[str, Any]:
        """Evaluate one predicted {0,1,2} NIfTI mask against a ground-truth NIfTI mask."""
        pred_meta = validate_input_nifti(pred_path)
        gt_meta = validate_input_nifti(gt_path)
        pred_img = nib.load(pred_meta.input_path)
        gt_img = nib.load(gt_meta.input_path)

        ok, geom = check_geometry_match(pred_img, gt_img)
        if not ok:
            raise ModelError(
                ErrorCode.INVALID_IMAGE,
                "Prediction and ground-truth masks do not share the same spatial geometry.",
                status_code=400,
                details=geom,
            )

        pred = np.round(np.asarray(pred_img.dataobj)).astype(np.uint8)
        gt = np.round(np.asarray(gt_img.dataobj)).astype(np.uint8)
        voxel_vol_ml = float(np.prod(gt_meta.voxel_spacing_mm)) / 1000.0

        def _metrics(p_bin: np.ndarray, g_bin: np.ndarray) -> tuple[float, float]:
            inter = int(np.count_nonzero(p_bin & g_bin))
            union = int(np.count_nonzero(p_bin | g_bin))
            denom = int(np.count_nonzero(p_bin)) + int(np.count_nonzero(g_bin))
            if denom == 0:
                return 1.0, 1.0
            return round((2.0 * inter) / denom, 5), round(inter / union if union > 0 else 0.0, 5)

        l_dice, l_iou = _metrics(pred >= 1, gt >= 1)
        c_dice, c_iou = _metrics(pred == 2, gt == 2)
        gt_c_vox = int(np.count_nonzero(gt == 2))
        pred_c_vox = int(np.count_nonzero(pred == 2))
        return {
            "pred_path": pred_meta.input_path,
            "gt_path": gt_meta.input_path,
            "shape": list(gt_meta.shape),
            "voxel_spacing_mm": list(gt_meta.voxel_spacing_mm),
            "liver_dice": l_dice,
            "liver_iou": l_iou,
            "cancer_dice": c_dice,
            "cancer_iou": c_iou,
            "has_gt_cancer": gt_c_vox > 0,
            "has_pred_cancer": pred_c_vox > 0,
            "gt_cancer_ml": round(gt_c_vox * voxel_vol_ml, 4),
            "pred_cancer_ml": round(pred_c_vox * voxel_vol_ml, 4),
        }

    def render_preview(
        self,
        ct_path: str | Path,
        mask_path: str | Path,
        output_png_path: str | Path,
        *,
        gt_mask_path: str | Path | None = None,
        slice_index: int | None = None,
        window_width: float = 150.0,
        window_level: float = 50.0,
    ) -> dict[str, Any]:
        """Export a headless CT liver-window overlay preview PNG."""
        from .preview import render_overlay_preview

        return render_overlay_preview(
            ct_path=ct_path,
            mask_path=mask_path,
            output_png_path=output_png_path,
            gt_mask_path=gt_mask_path,
            slice_index=slice_index,
            window_width=window_width,
            window_level=window_level,
        )
