"""Structured request, response, validation, and traceability schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Modality = Literal["CT", "MR"]
ComposeOperation = Literal["union", "intersection", "difference"]


@dataclass(frozen=True)
class ImageValidationResult:
    """Metadata returned after validating a 3D NIfTI input image."""

    valid: bool
    input_path: str
    shape: tuple[int, int, int]
    voxel_spacing_mm: tuple[float, float, float]
    affine: list[list[float]]
    dtype: str
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LesionTaskSpec:
    """Metadata describing one supported lesion segmentation task."""

    task: str
    modality: Modality
    backend: str
    description: str
    labels: dict[int, str]
    primary_lesion_labels: tuple[str, ...]
    auxiliary_labels: tuple[str, ...] = ()
    requirements: tuple[str, ...] = ()
    license: str = "Apache-2.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "modality": self.modality,
            "backend": self.backend,
            "description": self.description,
            "labels": {str(k): v for k, v in self.labels.items()},
            "primary_lesion_labels": list(self.primary_lesion_labels),
            "auxiliary_labels": list(self.auxiliary_labels),
            "requirements": list(self.requirements),
            "license": self.license,
        }


@dataclass(frozen=True)
class RegionMeasurement:
    """Quantitative measurements for one segmented label or binary mask.

    ``bbox_min`` and ``bbox_max`` are inclusive 3D voxel index bounds.
    Volume units are ``mm^3`` (``volume_mm3``) and ``mL`` (``volume_ml``).
    """

    name: str
    label_id: int
    mask_path: str
    voxel_count: int
    volume_mm3: float
    volume_ml: float
    is_empty: bool
    bbox_min: tuple[int, int, int] | None = None
    bbox_max: tuple[int, int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SegmentationRequest:
    """Input parameters for running a lesion segmentation task."""

    input_path: str
    task: str
    output_dir: str
    targets: list[str] | None = None
    device: str = "auto"
    fast: bool = False
    quiet: bool = True
    task_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SegmentationResult:
    """Structured output returned after executing lesion segmentation."""

    task: str
    modality: Modality
    backend: str
    input_path: str
    output_dir: str
    multilabel_mask_path: str
    device_used: str
    elapsed_seconds: float
    image_shape: tuple[int, ...]
    voxel_spacing_mm: tuple[float, ...]
    regions: list[RegionMeasurement] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    task_id: str | None = None
    model_version: str | None = None
    checkpoint_name: str | None = None
    checkpoint_sha256: str | None = None
    configuration: str | None = None
    folds: list[int | str] = field(default_factory=list)
    inference_parameters: dict[str, Any] = field(default_factory=dict)
    load_seconds: float | None = None
    inference_seconds: float | None = None
    execution_record_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["regions"] = [region.to_dict() for region in self.regions]
        return data


@dataclass(frozen=True)
class ComposeResult:
    """Structured output returned after boolean mask composition."""

    operation: ComposeOperation
    name: str
    input_mask_paths: list[str]
    output_mask_path: str
    measurement: RegionMeasurement

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["measurement"] = self.measurement.to_dict()
        return data
