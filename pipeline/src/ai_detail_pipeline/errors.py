"""Errors with stable codes suitable for API and job-record reporting."""

from __future__ import annotations

from typing import Any


class PipelineError(RuntimeError):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), "details": self.details}


class ResourceUnavailable(PipelineError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("resource_unavailable", message, details)


class ProviderUnavailable(PipelineError):
    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("provider_unavailable", message, details)

