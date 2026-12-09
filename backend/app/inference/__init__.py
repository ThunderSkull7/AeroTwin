"""Model loading and inference adapters for the AeroTwin backend."""

from backend.app.inference.base import BaseModelAdapter
from backend.app.inference.manager import ModelManager
from backend.app.inference.mock_adapter import MockPINNAdapter
from backend.app.inference.types import (
    InferenceExecutionError,
    InferenceResult,
    ModelState,
    ModelStatus,
    ModelUnavailableError,
)

__all__ = [
    "BaseModelAdapter",
    "InferenceExecutionError",
    "InferenceResult",
    "MockPINNAdapter",
    "ModelManager",
    "ModelState",
    "ModelStatus",
    "ModelUnavailableError",
]
