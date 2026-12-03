"""
Shared API contract for the medical lesion segmentation agent.

A: implement MedSAMVisionService according to VisionService.
B: call the service through this Protocol; do not import MedSAM internals.

Freeze this file jointly before parallel implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence
import numpy as np


BBox = tuple[int, int, int, int]  # (x1, y1, x2, y2), right/bottom exclusive


class VisionError(Exception):
    """Expected, user-actionable error raised by the vision service."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        self.code = code
        self.message = message
        self.retryable = retryable
        super().__init__(message)


@dataclass
class PreprocessConfig:
    convert_to_rgb: bool = True
    ensure_uint8: bool = True


@dataclass
class SegmentationConfig:
    mask_threshold: float = 0.5


@dataclass
class PostprocessConfig:
    method: str = "none"  # none | largest_component | remove_small_components | fill_holes
    min_component_area: int = 0
    keep_largest: bool = False


@dataclass
class FileCheckResult:
    valid: bool
    path: str
    format: str | None = None
    width: int | None = None
    height: int | None = None
    channels: int | None = None
    file_size_bytes: int | None = None
    error_code: str = ""
    message: str = ""


@dataclass
class ImageData:
    image: np.ndarray  # RGB uint8 HxWx3
    path: str
    width: int
    height: int
    original_mode: str = ""


@dataclass
class PreprocessResult:
    image: np.ndarray  # RGB uint8 HxWx3; v1.0 does not change H/W
    original_shape: tuple[int, int]
    output_shape: tuple[int, int]
    operations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ModelInfo:
    name: str
    checkpoint: str
    device: str
    initialized: bool


@dataclass
class SegmentationResult:
    mask: np.ndarray  # uint8 HxW, values 0/1, same H/W as input image
    bbox: BBox
    inference_time_ms: float
    model_name: str
    checkpoint_name: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MaskInspection:
    valid: bool
    height: int
    width: int
    foreground_pixels: int
    area_ratio: float
    is_empty: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class PostprocessResult:
    mask: np.ndarray  # uint8 HxW, values 0/1
    method: str
    changed_pixels: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricsResult:
    dice: float
    iou: float
    precision: float
    recall: float
    tp: int
    fp: int
    fn: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SaveResult:
    saved: bool
    output_dir: str
    files: dict[str, str] = field(default_factory=dict)
    message: str = ""


class VisionService(Protocol):
    """Stable interface consumed by the agent layer."""

    def initialize(self, checkpoint_path: str, device: str = "cuda") -> ModelInfo: ...

    def check_file(self, file_path: str) -> FileCheckResult: ...

    def load_image(self, file_path: str) -> ImageData: ...

    def preprocess_image(
        self,
        image: np.ndarray,
        config: PreprocessConfig | None = None,
    ) -> PreprocessResult: ...

    def segment(
        self,
        image: np.ndarray,
        bbox: BBox,
        config: SegmentationConfig | None = None,
    ) -> SegmentationResult: ...

    def inspect_mask(
        self,
        mask: np.ndarray,
        expected_shape: tuple[int, int] | None = None,
    ) -> MaskInspection: ...

    def postprocess_mask(
        self,
        mask: np.ndarray,
        config: PostprocessConfig,
    ) -> PostprocessResult: ...

    def calculate_metrics(
        self,
        pred_mask: np.ndarray,
        gt_mask: np.ndarray,
    ) -> MetricsResult: ...

    def visualize(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.4,
    ) -> np.ndarray: ...

    def save_result(
        self,
        output_dir: str,
        image_id: str,
        original_image: np.ndarray,
        mask: np.ndarray,
        overlay: np.ndarray,
        metadata: dict[str, Any],
    ) -> SaveResult: ...
