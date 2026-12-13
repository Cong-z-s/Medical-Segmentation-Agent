"""Stable error codes and structured exceptions for the CT lesion model layer."""

from __future__ import annotations

from typing import Any


class ErrorCode:
    INVALID_REQUEST = "INVALID_REQUEST"
    INPUT_NOT_FOUND = "INPUT_NOT_FOUND"
    INVALID_IMAGE = "INVALID_IMAGE"
    MODEL_NOT_READY = "MODEL_NOT_READY"
    DEVICE_UNAVAILABLE = "DEVICE_UNAVAILABLE"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    OUTPUT_VALIDATION_FAILED = "OUTPUT_VALIDATION_FAILED"
    SERVER_BUSY = "SERVER_BUSY"
    OUTPUT_CONFLICT = "OUTPUT_CONFLICT"


class ModelError(Exception):
    """Structured exception carrying a machine-readable error code and HTTP status."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}

    def to_error_dict(self, *, tool: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error_code": self.code,
            "error": self.message,
        }
        if tool is not None:
            payload["tool"] = tool
        if self.details:
            payload["details"] = self.details
        return payload
