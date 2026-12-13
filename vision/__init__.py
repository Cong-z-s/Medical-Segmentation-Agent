"""Standalone CT lesion segmentation model package and Agent-facing interfaces."""

from .errors import ErrorCode, ModelError
from .interface import LesionAgentInterface
from .lesion_model import LesionSegmentationModel, TotalSegLesionBackend, resolve_device
from .nnunet_backend import NNUNET_LIVER_SPEC, NNUNET_LIVER_TASK_NAME, NNUNetLiverBackend
from .registry import BUILTIN_TOTALSEG_LESION_SPECS, BaseLesionBackend, LesionTaskRegistry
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
from .validation import check_geometry_match, validate_input_nifti, validate_output_nifti


def create_app(*args, **kwargs):
    """Lazily import Starlette HTTP app so training-only environments need no web deps."""
    from .api_server import create_app as _create_app

    return _create_app(*args, **kwargs)


__all__ = [
    "BUILTIN_TOTALSEG_LESION_SPECS",
    "BaseLesionBackend",
    "ComposeOperation",
    "ComposeResult",
    "ErrorCode",
    "ImageValidationResult",
    "LesionAgentInterface",
    "LesionSegmentationModel",
    "LesionTaskRegistry",
    "LesionTaskSpec",
    "Modality",
    "ModelError",
    "NNUNET_LIVER_SPEC",
    "NNUNET_LIVER_TASK_NAME",
    "NNUNetLiverBackend",
    "RegionMeasurement",
    "SegmentationRequest",
    "SegmentationResult",
    "TotalSegLesionBackend",
    "check_geometry_match",
    "create_app",
    "resolve_device",
    "validate_input_nifti",
    "validate_output_nifti",
]
