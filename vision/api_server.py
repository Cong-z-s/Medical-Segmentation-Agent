"""Non-blocking, single-GPU-safe HTTP API server for the CT lesion segmentation model.

Notes for integrators:
- All input_path / output_dir / mask_path parameters refer to files on the SERVER filesystem.
  This service does not handle browser file uploads.
- Only one segmentation inference runs at a time to protect single-GPU VRAM; concurrent
  segmentation requests receive HTTP 429 with error_code="SERVER_BUSY".
- Concurrent writes to the same resolved output_dir receive HTTP 409 ("OUTPUT_CONFLICT").
"""

from __future__ import annotations

import argparse
import asyncio
import threading
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .errors import ErrorCode, ModelError
from .interface import LesionAgentInterface
from .lesion_model import LesionSegmentationModel

_ERROR_HTTP_STATUS = {
    ErrorCode.INVALID_REQUEST: 400,
    ErrorCode.INVALID_IMAGE: 400,
    ErrorCode.INPUT_NOT_FOUND: 404,
    ErrorCode.OUTPUT_CONFLICT: 409,
    ErrorCode.SERVER_BUSY: 429,
    ErrorCode.INFERENCE_FAILED: 500,
    ErrorCode.OUTPUT_VALIDATION_FAILED: 500,
    ErrorCode.MODEL_NOT_READY: 503,
    ErrorCode.DEVICE_UNAVAILABLE: 503,
}


def _status_for_response(res: dict[str, Any]) -> int:
    if res.get("ok"):
        return 200
    return _ERROR_HTTP_STATUS.get(res.get("error_code", ""), 400)


async def _parse_json_object(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:
        raise ModelError(
            ErrorCode.INVALID_REQUEST,
            f"Request body must be valid JSON: {exc}",
            status_code=400,
        ) from exc
    if not isinstance(payload, dict):
        raise ModelError(
            ErrorCode.INVALID_REQUEST,
            "Request body must be a JSON object.",
            status_code=400,
        )
    return payload


def create_app(model: LesionSegmentationModel | None = None) -> Starlette:
    interface = LesionAgentInterface(model=model)
    gpu_lock = threading.Lock()
    dir_guard = threading.Lock()
    active_output_dirs: set[str] = set()

    def _run_guarded_segment(payload: dict[str, Any]) -> dict[str, Any]:
        raw_out = payload.get("output_dir")
        resolved_out = (
            str(Path(raw_out).expanduser().resolve())
            if isinstance(raw_out, str) and raw_out.strip()
            else None
        )

        if resolved_out is not None:
            with dir_guard:
                if resolved_out in active_output_dirs:
                    return ModelError(
                        ErrorCode.OUTPUT_CONFLICT,
                        f"Another request is currently writing to output_dir: {resolved_out}",
                        status_code=409,
                        details={"output_dir": resolved_out},
                    ).to_error_dict(tool="segment_lesion")
                active_output_dirs.add(resolved_out)

        acquired = gpu_lock.acquire(blocking=False)
        if not acquired:
            if resolved_out is not None:
                with dir_guard:
                    active_output_dirs.discard(resolved_out)
            return ModelError(
                ErrorCode.SERVER_BUSY,
                "Another segmentation inference is currently running on this GPU. Retry later.",
                status_code=429,
            ).to_error_dict(tool="segment_lesion")

        try:
            return interface.dispatch("segment_lesion", payload)
        finally:
            gpu_lock.release()
            if resolved_out is not None:
                with dir_guard:
                    active_output_dirs.discard(resolved_out)

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "busy": gpu_lock.locked(),
                "tasks": interface.model.registry.task_names(),
            }
        )

    async def capabilities(request: Request) -> JSONResponse:
        modality = request.query_params.get("modality")
        include_weights = request.query_params.get("include_weights", "true").lower() != "false"
        args: dict[str, Any] = {"include_weight_status": include_weights}
        if modality:
            args["modality"] = modality
        res = await asyncio.to_thread(interface.dispatch, "list_lesion_capabilities", args)
        return JSONResponse(res, status_code=_status_for_response(res))

    async def tools(request: Request) -> JSONResponse:
        modality = request.query_params.get("modality")
        return JSONResponse({"tools": interface.tool_schemas(modality=modality)})

    async def validate_image(request: Request) -> JSONResponse:
        try:
            payload = await _parse_json_object(request)
        except ModelError as exc:
            return JSONResponse(exc.to_error_dict(tool="validate_ct_image"), status_code=exc.status_code)
        res = await asyncio.to_thread(interface.dispatch, "validate_ct_image", payload)
        return JSONResponse(res, status_code=_status_for_response(res))

    async def segment(request: Request) -> JSONResponse:
        try:
            payload = await _parse_json_object(request)
        except ModelError as exc:
            return JSONResponse(exc.to_error_dict(tool="segment_lesion"), status_code=exc.status_code)
        res = await asyncio.to_thread(_run_guarded_segment, payload)
        return JSONResponse(res, status_code=_status_for_response(res))

    async def inspect_mask(request: Request) -> JSONResponse:
        try:
            payload = await _parse_json_object(request)
        except ModelError as exc:
            return JSONResponse(exc.to_error_dict(tool="inspect_lesion_mask"), status_code=exc.status_code)
        res = await asyncio.to_thread(interface.dispatch, "inspect_lesion_mask", payload)
        return JSONResponse(res, status_code=_status_for_response(res))

    async def compose(request: Request) -> JSONResponse:
        try:
            payload = await _parse_json_object(request)
        except ModelError as exc:
            return JSONResponse(exc.to_error_dict(tool="compose_lesion_masks"), status_code=exc.status_code)
        res = await asyncio.to_thread(interface.dispatch, "compose_lesion_masks", payload)
        return JSONResponse(res, status_code=_status_for_response(res))

    async def postprocess(request: Request) -> JSONResponse:
        try:
            payload = await _parse_json_object(request)
        except ModelError as exc:
            return JSONResponse(exc.to_error_dict(tool="postprocess_lesion_mask"), status_code=exc.status_code)
        res = await asyncio.to_thread(interface.dispatch, "postprocess_lesion_mask", payload)
        return JSONResponse(res, status_code=_status_for_response(res))

    async def evaluate(request: Request) -> JSONResponse:
        try:
            payload = await _parse_json_object(request)
        except ModelError as exc:
            return JSONResponse(exc.to_error_dict(tool="evaluate_segmentation"), status_code=exc.status_code)
        res = await asyncio.to_thread(interface.dispatch, "evaluate_segmentation", payload)
        return JSONResponse(res, status_code=_status_for_response(res))

    async def preview(request: Request) -> JSONResponse:
        try:
            payload = await _parse_json_object(request)
        except ModelError as exc:
            return JSONResponse(exc.to_error_dict(tool="render_overlay_preview"), status_code=exc.status_code)
        res = await asyncio.to_thread(interface.dispatch, "render_overlay_preview", payload)
        return JSONResponse(res, status_code=_status_for_response(res))

    async def dispatch(request: Request) -> JSONResponse:
        try:
            payload = await _parse_json_object(request)
        except ModelError as exc:
            return JSONResponse(exc.to_error_dict(), status_code=exc.status_code)
        tool_name = payload.get("tool") or payload.get("name")
        arguments = payload.get("arguments") or {}
        if not isinstance(tool_name, str) or not tool_name:
            err = ModelError(ErrorCode.INVALID_REQUEST, "Missing 'tool' field.", status_code=400)
            return JSONResponse(err.to_error_dict(), status_code=400)
        if tool_name == "segment_lesion":
            res = await asyncio.to_thread(_run_guarded_segment, arguments if isinstance(arguments, dict) else {})
        else:
            res = await asyncio.to_thread(interface.dispatch, tool_name, arguments)
        return JSONResponse(res, status_code=_status_for_response(res))

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/capabilities", capabilities, methods=["GET"]),
            Route("/tools", tools, methods=["GET"]),
            Route("/validate", validate_image, methods=["POST"]),
            Route("/segment", segment, methods=["POST"]),
            Route("/inspect", inspect_mask, methods=["POST"]),
            Route("/compose", compose, methods=["POST"]),
            Route("/postprocess", postprocess, methods=["POST"]),
            Route("/evaluate", evaluate, methods=["POST"]),
            Route("/preview", preview, methods=["POST"]),
            Route("/dispatch", dispatch, methods=["POST"]),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CT Lesion Segmentation Model HTTP API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8800)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
