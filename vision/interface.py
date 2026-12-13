"""Standard Agent-facing tool schemas and JSON-in/JSON-out dispatcher with stable error codes."""

from __future__ import annotations

from typing import Any

from .errors import ErrorCode, ModelError
from .lesion_model import LesionSegmentationModel


class LesionAgentInterface:
    """Stable interface boundary between the CT lesion model layer and external Agents.

    Success envelope:
        {"ok": True, "tool": "<name>", "data": ...}
    Failure envelope:
        {"ok": False, "tool": "<name>", "error_code": "<CODE>", "error": "...", "details": {...}}
    """

    def __init__(self, model: LesionSegmentationModel | None = None) -> None:
        self.model = model or LesionSegmentationModel()

    def tool_schemas(self, modality: str | None = None) -> list[dict[str, Any]]:
        """Return OpenAI Function Calling compatible tool schemas."""
        task_enum = self.model.registry.task_names(modality=modality)  # type: ignore[arg-type]
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_lesion_capabilities",
                    "description": (
                        "Query supported CT lesion segmentation tasks, target labels, "
                        "model version, and local weight readiness."
                    ),
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "modality": {
                                "type": "string",
                                "enum": ["CT"],
                                "description": "Optional modality filter (CT).",
                            },
                            "include_weight_status": {
                                "type": "boolean",
                                "description": "Whether to check local weight readiness (default: true).",
                            },
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "validate_ct_image",
                    "description": (
                        "Validate a server-local 3D NIfTI (.nii/.nii.gz) CT file before inference: "
                        "checks existence, readability, 3D dimensions, positive voxel spacing, and valid affine."
                    ),
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "input_path": {
                                "type": "string",
                                "description": "Server-accessible file path to a 3D .nii or .nii.gz CT image.",
                            },
                        },
                        "required": ["input_path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "segment_lesion",
                    "description": (
                        "Run 3D CT liver & cancer segmentation on a server-local NIfTI file. "
                        "Outputs multilabel mask (0=background, 1=liver parenchyma, 2=cancer), "
                        "whole-liver binary mask (includes cancer), and cancer binary mask, plus "
                        "volumes in mm3/mL, inclusive 3D voxel bbox, model version, and execution record. "
                        "For liver_tumor_nnunet, fast=true disables test-time mirroring augmentation."
                    ),
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "input_path": {
                                "type": "string",
                                "description": "Server-accessible path to input 3D .nii or .nii.gz CT image.",
                            },
                            "task": {
                                "type": "string",
                                "enum": task_enum,
                                "description": "Registered task name (default: liver_tumor_nnunet).",
                            },
                            "output_dir": {
                                "type": "string",
                                "description": "Server-accessible directory where masks and execution_record.json are written.",
                            },
                            "targets": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": (
                                    "Optional list of labels to export as binary masks. "
                                    "For liver_tumor_nnunet allowed values are ['liver', 'cancer'] (default: both)."
                                ),
                            },
                            "device": {
                                "type": "string",
                                "enum": ["auto", "gpu", "cuda", "mps", "cpu"],
                                "description": "Inference device (default: auto).",
                            },
                            "fast": {
                                "type": "boolean",
                                "description": "If true, disables mirroring TTA for faster inference (default: false).",
                            },
                            "task_id": {
                                "type": "string",
                                "description": "Optional caller-generated task ID saved into execution_record.json for traceability.",
                            },
                        },
                        "required": ["input_path", "output_dir"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "inspect_lesion_mask",
                    "description": (
                        "Inspect a server-local 3D NIfTI mask file and return voxel count, "
                        "volume (mm3 and mL), empty status, and inclusive 3D voxel bounding box."
                    ),
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "mask_path": {
                                "type": "string",
                                "description": "Server-accessible path to the NIfTI mask file.",
                            },
                            "name": {
                                "type": "string",
                                "description": "Optional display name for the inspected region.",
                            },
                        },
                        "required": ["mask_path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "compose_lesion_masks",
                    "description": (
                        "Combine multiple spatially aligned server-local NIfTI masks using union, "
                        "intersection, or ordered difference (first mask minus subsequent masks)."
                    ),
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "mask_paths": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"type": "string"},
                                "description": "Ordered list of server-accessible NIfTI mask paths.",
                            },
                            "operation": {
                                "type": "string",
                                "enum": ["union", "intersection", "difference"],
                            },
                            "output_path": {
                                "type": "string",
                                "description": "Server-accessible destination path for the composed .nii.gz mask.",
                            },
                            "name": {
                                "type": "string",
                                "description": "Optional display name for the derived region.",
                            },
                        },
                        "required": ["mask_paths", "operation", "output_path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "postprocess_lesion_mask",
                    "description": (
                        "Apply 3D anatomical-prior and connected-component postprocessing to a "
                        "{0,1,2} multilabel liver/cancer NIfTI mask: keep largest liver component, "
                        "clip cancer inside liver, and remove tiny isolated cancer false positives."
                    ),
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "multilabel_path": {
                                "type": "string",
                                "description": "Server-accessible path to the {0,1,2} multilabel NIfTI mask.",
                            },
                            "output_dir": {
                                "type": "string",
                                "description": "Server-accessible directory for postprocessed NIfTI outputs.",
                            },
                            "keep_largest_liver_cc": {
                                "type": "boolean",
                                "description": "Keep only the largest 3D whole-liver connected component (default: true).",
                            },
                            "clip_cancer_to_liver": {
                                "type": "boolean",
                                "description": "Clip cancer voxels to lie within the whole-liver mask (default: true).",
                            },
                            "min_cancer_volume_mm3": {
                                "type": "number",
                                "description": "Minimum physical volume (mm^3) to retain a cancer component (default: 50.0).",
                            },
                        },
                        "required": ["multilabel_path", "output_dir"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "evaluate_segmentation",
                    "description": (
                        "Compute Dice, IoU, and volume metrics for a predicted {0,1,2} liver/cancer "
                        "NIfTI mask against a spatially aligned ground-truth NIfTI mask."
                    ),
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "pred_path": {
                                "type": "string",
                                "description": "Server-accessible path to predicted {0,1,2} NIfTI mask.",
                            },
                            "gt_path": {
                                "type": "string",
                                "description": "Server-accessible path to ground-truth {0,1,2} NIfTI mask.",
                            },
                        },
                        "required": ["pred_path", "gt_path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "render_overlay_preview",
                    "description": (
                        "Export a side-by-side CT liver-window (W=150, L=50) axial overlay PNG "
                        "(green=liver, red=cancer) for Web display or clinical review."
                    ),
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "ct_path": {
                                "type": "string",
                                "description": "Server-accessible path to 3D CT NIfTI image.",
                            },
                            "mask_path": {
                                "type": "string",
                                "description": "Server-accessible path to predicted {0,1,2} NIfTI mask.",
                            },
                            "output_png_path": {
                                "type": "string",
                                "description": "Server-accessible destination path for output PNG.",
                            },
                            "gt_mask_path": {
                                "type": "string",
                                "description": "Optional ground-truth {0,1,2} mask for 3-panel comparison.",
                            },
                            "slice_index": {
                                "type": "integer",
                                "description": "Optional axial slice index; omitted auto-selects max lesion slice.",
                            },
                            "window_width": {"type": "number"},
                            "window_level": {"type": "number"},
                        },
                        "required": ["ct_path", "mask_path", "output_png_path"],
                    },
                },
            },
        ]

    def _require_field(self, args: dict[str, Any], field: str) -> Any:
        if field not in args or args[field] is None:
            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                f"Missing required argument '{field}'.",
                status_code=400,
                details={"missing_field": field},
            )
        return args[field]

    def dispatch(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a tool call by name and return a uniform JSON-serializable envelope."""
        if arguments is not None and not isinstance(arguments, dict):
            return ModelError(
                ErrorCode.INVALID_REQUEST,
                "arguments must be a JSON object (dict).",
                status_code=400,
            ).to_error_dict(tool=tool_name)

        args = arguments or {}
        try:
            if tool_name == "list_lesion_capabilities":
                include_weights = args.get("include_weight_status", True)
                if not isinstance(include_weights, bool):
                    raise ModelError(
                        ErrorCode.INVALID_REQUEST,
                        "include_weight_status must be a boolean.",
                        status_code=400,
                    )
                data = self.model.list_capabilities(
                    modality=args.get("modality"),
                    include_weight_status=include_weights,
                )
                return {"ok": True, "tool": tool_name, "data": data}

            if tool_name == "validate_ct_image":
                input_path = self._require_field(args, "input_path")
                meta = self.model.validate_input(input_path)
                return {"ok": True, "tool": tool_name, "data": meta.to_dict()}

            if tool_name == "segment_lesion":
                input_path = self._require_field(args, "input_path")
                output_dir = self._require_field(args, "output_dir")
                task = args.get("task", "liver_tumor_nnunet")
                fast = args.get("fast", False)
                if not isinstance(fast, bool):
                    raise ModelError(
                        ErrorCode.INVALID_REQUEST,
                        "fast must be a boolean.",
                        status_code=400,
                    )
                result = self.model.segment(
                    input_path=input_path,
                    task=task,
                    output_dir=output_dir,
                    targets=args.get("targets"),
                    device=args.get("device", "auto"),
                    fast=fast,
                    task_id=args.get("task_id"),
                )
                return {"ok": True, "tool": tool_name, "data": result.to_dict()}

            if tool_name == "inspect_lesion_mask":
                mask_path = self._require_field(args, "mask_path")
                measurement = self.model.inspect_mask(
                    mask_path=mask_path,
                    name=args.get("name"),
                )
                return {"ok": True, "tool": tool_name, "data": measurement.to_dict()}

            if tool_name == "compose_lesion_masks":
                mask_paths = self._require_field(args, "mask_paths")
                operation = self._require_field(args, "operation")
                output_path = self._require_field(args, "output_path")
                composed = self.model.compose_masks(
                    mask_paths=mask_paths,
                    operation=operation,
                    output_path=output_path,
                    name=args.get("name"),
                )
                return {"ok": True, "tool": tool_name, "data": composed.to_dict()}

            if tool_name == "postprocess_lesion_mask":
                multilabel_path = self._require_field(args, "multilabel_path")
                output_dir = self._require_field(args, "output_dir")
                data = self.model.postprocess_mask(
                    multilabel_path=multilabel_path,
                    output_dir=output_dir,
                    keep_largest_liver_cc=bool(args.get("keep_largest_liver_cc", True)),
                    clip_cancer_to_liver=bool(args.get("clip_cancer_to_liver", True)),
                    min_cancer_volume_mm3=float(args.get("min_cancer_volume_mm3", 50.0)),
                )
                return {"ok": True, "tool": tool_name, "data": data}

            if tool_name == "evaluate_segmentation":
                pred_path = self._require_field(args, "pred_path")
                gt_path = self._require_field(args, "gt_path")
                data = self.model.evaluate_case(pred_path=pred_path, gt_path=gt_path)
                return {"ok": True, "tool": tool_name, "data": data}

            if tool_name == "render_overlay_preview":
                ct_path = self._require_field(args, "ct_path")
                mask_path = self._require_field(args, "mask_path")
                output_png_path = self._require_field(args, "output_png_path")
                data = self.model.render_preview(
                    ct_path=ct_path,
                    mask_path=mask_path,
                    output_png_path=output_png_path,
                    gt_mask_path=args.get("gt_mask_path"),
                    slice_index=args.get("slice_index"),
                    window_width=float(args.get("window_width", 150.0)),
                    window_level=float(args.get("window_level", 50.0)),
                )
                return {"ok": True, "tool": tool_name, "data": data}

            raise ModelError(
                ErrorCode.INVALID_REQUEST,
                f"Unknown tool '{tool_name}'.",
                status_code=400,
                details={"tool": tool_name},
            )
        except ModelError as exc:
            return exc.to_error_dict(tool=tool_name)
        except Exception as exc:
            return ModelError(
                ErrorCode.INFERENCE_FAILED,
                f"Unexpected error: {type(exc).__name__}: {exc}",
                status_code=500,
            ).to_error_dict(tool=tool_name)
