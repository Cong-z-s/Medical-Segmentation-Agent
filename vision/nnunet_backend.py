"""Fixed-version nnU-Net v2 inference backend for CT liver & cancer segmentation (liver-v1)."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from .errors import ErrorCode, ModelError
from .lesion_model import _save_binary_nifti, measure_binary_mask
from .registry import BaseLesionBackend
from .schemas import LesionTaskSpec, RegionMeasurement, SegmentationRequest, SegmentationResult
from .validation import validate_input_nifti, validate_output_nifti

NNUNET_LIVER_TASK_NAME = "liver_tumor_nnunet"
MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_RELEASE_DIR = MODEL_DIR.parent / "checkpoints" / "liver-v1"
DEFAULT_NNUNET_RESULTS_DIR = MODEL_DIR.parent / "nnunet_work" / "nnUNet_results"

NNUNET_LIVER_SPEC = LesionTaskSpec(
    task=NNUNET_LIVER_TASK_NAME,
    modality="CT",
    backend="nnunetv2",
    description=(
        "基于 MSD Task03_Liver 自训练的 nnU-Net v2 3D CT 肝脏与肝肿瘤分割模型（liver-v1），"
        "多标签 0=背景、1=肝实质、2=肝肿瘤；导出的整肝掩膜 (liver) 包含肿瘤区域。"
    ),
    labels={1: "liver", 2: "cancer"},
    primary_lesion_labels=("cancer",),
    auxiliary_labels=("liver",),
    requirements=("仅适用于 3D 腹部 CT NIfTI (.nii / .nii.gz)",),
    license="CC-BY-SA-4.0",
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_and_verify_torch_device(device: str) -> tuple[str, Any]:
    import torch

    if not isinstance(device, str) or not device.strip():
        raise ModelError(
            ErrorCode.INVALID_REQUEST,
            "device must be one of: auto, gpu, cuda, mps, cpu.",
            status_code=400,
        )
    normalized = device.strip().lower()
    if normalized not in {"auto", "gpu", "cuda", "mps", "cpu"}:
        raise ModelError(
            ErrorCode.INVALID_REQUEST,
            f"Unsupported device '{device}'. Allowed values: auto, gpu, cuda, mps, cpu.",
            status_code=400,
        )
    if normalized == "auto":
        if torch.cuda.is_available():
            return "gpu", torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", torch.device("mps")
        return "cpu", torch.device("cpu")
    if normalized in {"gpu", "cuda"}:
        if not torch.cuda.is_available():
            raise ModelError(
                ErrorCode.DEVICE_UNAVAILABLE,
                "Requested GPU/CUDA device is not available in this Python environment.",
                status_code=503,
                details={"requested_device": device},
            )
        return "gpu", torch.device("cuda")
    if normalized == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ModelError(
                ErrorCode.DEVICE_UNAVAILABLE,
                "Requested MPS device is not available on this host.",
                status_code=503,
                details={"requested_device": device},
            )
        return "mps", torch.device("mps")
    return "cpu", torch.device("cpu")


class NNUNetLiverBackend(BaseLesionBackend):
    """Loads and runs a fixed nnU-Net v2 Dataset003_Liver release or custom model folder."""

    name = "nnunetv2"
    _DEFAULT_CHECKPOINTS = (
        "checkpoint_best.safetensors",
        "checkpoint_final.safetensors",
        "checkpoint_best.pth",
        "checkpoint_final.pth",
    )

    def __init__(
        self,
        model_folder: str | Path | None = None,
        *,
        folds: tuple[int | str, ...] = (0,),
        checkpoint_name: str | None = None,
        model_version: str | None = None,
        configuration: str = "3d_fullres",
        tile_step_size: float = 0.5,
        use_gaussian: bool = True,
    ) -> None:
        if model_folder is not None:
            self.model_folder = Path(model_folder).expanduser().resolve()
        elif DEFAULT_RELEASE_DIR.is_dir():
            self.model_folder = DEFAULT_RELEASE_DIR.resolve()
        else:
            dataset_root = (DEFAULT_NNUNET_RESULTS_DIR / "Dataset003_Liver").resolve()
            candidates = [
                dataset_root / "nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres",
                dataset_root / "nnUNetTrainer__nnUNetPlans__3d_fullres",
            ]
            chosen = candidates[0]
            for cand in candidates:
                if cand.is_dir():
                    chosen = cand
                    break
            self.model_folder = chosen

        self._manifest = self._load_manifest()
        self.model_version = model_version or self._manifest.get("model_version") or "liver-custom"
        self.configuration = self._manifest.get("configuration") or configuration
        self.folds = tuple(self._manifest.get("folds", folds)) if model_folder is None else folds
        self.checkpoint_name = (
            checkpoint_name
            or self._manifest.get("checkpoint_name")
            or self._resolve_checkpoint_name(self.model_folder, self.folds)
        )
        self.tile_step_size = float(tile_step_size)
        self.use_gaussian = bool(use_gaussian)
        self._cached_sha256: str | None = self._manifest.get("checkpoint_sha256")

    def _load_manifest(self) -> dict[str, Any]:
        manifest_path = self.model_folder / "model_manifest.json"
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
        return {}

    @classmethod
    def _resolve_checkpoint_name(cls, model_folder: Path, folds: tuple[int | str, ...]) -> str:
        for name in cls._DEFAULT_CHECKPOINTS:
            if any((model_folder / f"fold_{f}" / name).is_file() for f in folds):
                return name
        return cls._DEFAULT_CHECKPOINTS[0]

    def _checkpoint_sha256(self) -> str | None:
        if self._cached_sha256:
            return self._cached_sha256
        for fold in self.folds:
            ckpt = self.model_folder / f"fold_{fold}" / self.checkpoint_name
            if ckpt.is_file():
                self._cached_sha256 = _file_sha256(ckpt)
                return self._cached_sha256
        return None

    def supported_tasks(self) -> dict[str, LesionTaskSpec]:
        return {NNUNET_LIVER_TASK_NAME: NNUNET_LIVER_SPEC}

    def check_weights(self, task: str) -> dict[str, Any]:
        if task != NNUNET_LIVER_TASK_NAME:
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                f"Unsupported task '{task}' for NNUNetLiverBackend.",
                status_code=400,
            )
        missing_files: list[str] = []
        for req_file in ("dataset.json", "plans.json"):
            p = self.model_folder / req_file
            if not p.is_file() or p.stat().st_size == 0:
                missing_files.append(req_file)

        ready_folds: list[int | str] = []
        missing_folds: list[int | str] = []
        for fold in self.folds:
            ckpt = self.model_folder / f"fold_{fold}" / self.checkpoint_name
            if ckpt.is_file() and ckpt.stat().st_size > 4096:
                ready_folds.append(fold)
            else:
                missing_folds.append(fold)
                missing_files.append(f"fold_{fold}/{self.checkpoint_name}")

        ready = (len(missing_files) == 0) and (len(ready_folds) > 0)
        return {
            "task": task,
            "ready": ready,
            "model_version": self.model_version,
            "configuration": self.configuration,
            "model_folder": str(self.model_folder),
            "expected_folds": list(self.folds),
            "ready_folds": ready_folds,
            "missing_folds": missing_folds,
            "missing_files": missing_files,
            "checkpoint_name": self.checkpoint_name,
            "checkpoint_sha256": self._checkpoint_sha256() if ready else None,
        }

    def prepare_weights(self, task: str) -> dict[str, Any]:
        status = self.check_weights(task)
        if not status["ready"]:
            raise ModelError(
                ErrorCode.MODEL_NOT_READY,
                f"Model weights or config files are incomplete under '{self.model_folder}'.",
                status_code=503,
                details={
                    "model_folder": str(self.model_folder),
                    "missing_files": status["missing_files"],
                },
            )
        return status

    def run(self, request: SegmentationRequest) -> SegmentationResult:
        # 1. Validate request parameters and target labels
        label_name_to_id = {name: idx for idx, name in NNUNET_LIVER_SPEC.labels.items()}
        if request.targets is None:
            selected_targets = ["liver", "cancer"]
        else:
            if not isinstance(request.targets, list) or not request.targets:
                raise ModelError(
                    ErrorCode.INVALID_REQUEST,
                    "targets must be a non-empty list of valid label names, or omitted.",
                    status_code=400,
                )
            if any(not isinstance(t, str) for t in request.targets):
                raise ModelError(
                    ErrorCode.INVALID_REQUEST,
                    "Every item in targets must be a string.",
                    status_code=400,
                )
            unknown = [t for t in request.targets if t not in label_name_to_id]
            if unknown:
                raise ModelError(
                    ErrorCode.INVALID_REQUEST,
                    f"Unsupported targets {unknown} for '{request.task}'. Valid: {sorted(label_name_to_id)}.",
                    status_code=400,
                    details={"unknown_targets": unknown, "valid_targets": sorted(label_name_to_id)},
                )
            selected_targets = list(dict.fromkeys(request.targets))

        if not isinstance(request.fast, bool):
            raise ModelError(ErrorCode.INVALID_REQUEST, "fast must be a boolean.", status_code=400)
        if not isinstance(request.output_dir, (str, Path)) or not str(request.output_dir).strip():
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                "output_dir must be a non-empty directory path.",
                status_code=400,
            )

        # 2. Validate model weights & input NIfTI before touching GPU
        status = self.prepare_weights(request.task)
        input_meta = validate_input_nifti(request.input_path)
        device_used, torch_device = _resolve_and_verify_torch_device(request.device)

        output_dir = Path(request.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        multilabel_path = output_dir / f"{request.task}_multilabel.nii.gz"

        use_mirroring = not request.fast
        inference_params = {
            "fast": request.fast,
            "tile_step_size": self.tile_step_size,
            "use_gaussian": self.use_gaussian,
            "use_mirroring": use_mirroring,
        }

        # 3. Load model and execute 3D nnU-Net v2 inference
        total_start = time.perf_counter()
        try:
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

            load_start = time.perf_counter()
            predictor = nnUNetPredictor(
                tile_step_size=self.tile_step_size,
                use_gaussian=self.use_gaussian,
                use_mirroring=use_mirroring,
                perform_everything_on_device=(torch_device.type == "cuda"),
                device=torch_device,
                verbose=not request.quiet,
                verbose_preprocessing=False,
                allow_tqdm=not request.quiet,
            )
            predictor.initialize_from_trained_model_folder(
                str(self.model_folder),
                use_folds=tuple(status["ready_folds"]),
                checkpoint_name=self.checkpoint_name,
            )
            load_seconds = round(time.perf_counter() - load_start, 3)

            infer_start = time.perf_counter()
            with tempfile.TemporaryDirectory() as tmp:
                tmp_out = Path(tmp) / "pred.nii.gz"
                predictor.predict_from_files_sequential(
                    [[input_meta.input_path]],
                    [str(tmp_out)],
                    save_probabilities=False,
                    overwrite=True,
                )
                if not tmp_out.is_file():
                    raise RuntimeError("nnUNetPredictor did not produce an output file.")
                shutil.move(str(tmp_out), str(multilabel_path))
            inference_seconds = round(time.perf_counter() - infer_start, 3)
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(
                ErrorCode.INFERENCE_FAILED,
                f"nnU-Net v2 inference failed: {exc}",
                status_code=500,
                details={"task": request.task, "device": device_used},
            ) from exc

        elapsed = round(time.perf_counter() - total_start, 3)

        # 4. Validate output mask geometry and label set {0, 1, 2}
        seg_img, seg_data, _ = validate_output_nifti(
            input_meta,
            multilabel_path,
            allowed_labels={0, 1, 2},
        )
        spacing_mm = tuple(float(v) for v in seg_img.header.get_zooms()[:3])
        image_shape = tuple(int(v) for v in seg_data.shape)

        whole_liver_mask = seg_data >= 1
        cancer_mask = seg_data == 2
        if np.any(cancer_mask & ~whole_liver_mask):
            raise ModelError(
                ErrorCode.OUTPUT_VALIDATION_FAILED,
                "Whole liver mask does not contain all predicted cancer voxels.",
                status_code=500,
            )

        regions: list[RegionMeasurement] = []
        for target_name in selected_targets:
            label_id = label_name_to_id[target_name]
            binary = whole_liver_mask if target_name == "liver" else cancer_mask
            region_path = output_dir / f"{request.task}__{target_name}.nii.gz"
            _save_binary_nifti(binary, seg_img, region_path)
            if not region_path.is_file() or region_path.stat().st_size == 0:
                raise ModelError(
                    ErrorCode.OUTPUT_VALIDATION_FAILED,
                    f"Failed to save derived binary mask: {region_path}",
                    status_code=500,
                )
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
        if not np.any(whole_liver_mask):
            warnings.append(
                "Whole liver mask is empty; please check input CT coverage, orientation, and prediction quality."
            )

        record_path = output_dir / "execution_record.json"
        result = SegmentationResult(
            task=request.task,
            modality="CT",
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
            model_version=self.model_version,
            checkpoint_name=self.checkpoint_name,
            checkpoint_sha256=status["checkpoint_sha256"],
            configuration=self.configuration,
            folds=list(status["ready_folds"]),
            inference_parameters=inference_params,
            load_seconds=load_seconds,
            inference_seconds=inference_seconds,
            execution_record_path=str(record_path),
        )

        # 5. Persist execution record for full traceability
        record = {
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "task_id": request.task_id,
            "request": request.to_dict(),
            "input_validation": input_meta.to_dict(),
            "model": {
                "model_version": self.model_version,
                "backend": self.name,
                "model_folder": str(self.model_folder),
                "configuration": self.configuration,
                "folds": list(status["ready_folds"]),
                "checkpoint_name": self.checkpoint_name,
                "checkpoint_sha256": status["checkpoint_sha256"],
            },
            "inference_parameters": inference_params,
            "result": result.to_dict(),
        }
        record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return result
