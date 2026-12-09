"""Types, states, and domain exceptions for the PINN inference layer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ModelState(str, Enum):
    """Lifecycle states of the configured PINN model artifact."""

    NOT_LOADED = "not_loaded"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"


class ModelUnavailableError(RuntimeError):
    """Raised when no usable model (and no allowed mock fallback) is available."""

    def __init__(self, message: str, status: ModelStatus) -> None:
        super().__init__(message)
        self.status = status


class InferenceExecutionError(RuntimeError):
    """Raised when model inference fails or produces invalid outputs."""


@dataclass(frozen=True)
class ModelStatus:
    """Snapshot describing the current model readiness and serving mode."""

    state: ModelState
    mode: str
    checkpoint: str | None
    device: str
    version: str | None = None
    error_message: str | None = None

    def to_health_dict(self) -> dict[str, Any]:
        """Serialize model status for /health without leaking internal tracebacks."""
        payload: dict[str, Any] = {
            "state": self.state.value,
            "mode": self.mode,
            "checkpoint": self.checkpoint,
            "device": self.device,
        }
        if self.error_message is not None:
            payload["error"] = self.error_message
        return payload

    def to_prediction_dict(self) -> dict[str, Any]:
        """Serialize model metadata for prediction responses."""
        return {
            "state": self.state.value,
            "mode": self.mode,
            "checkpoint": self.checkpoint,
            "device": self.device,
            "version": self.version,
        }


@dataclass(frozen=True)
class InferenceResult:
    """Ordered temperature predictions returned by the inference manager."""

    temperatures_k: list[float]
    is_mock: bool
    model_status: ModelStatus
