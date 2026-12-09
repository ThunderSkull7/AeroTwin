"""Abstract interface for AeroTwin PINN inference adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from backend.app.inference.types import ModelStatus


class BaseModelAdapter(ABC):
    """Interface separating backend orchestration from PyTorch/mock inference."""

    is_mock: bool = False

    @abstractmethod
    def load(self) -> None:
        """Load model weights and prepare the adapter for inference."""

    @abstractmethod
    def predict(self, coordinates: Sequence[Sequence[float]]) -> list[float]:
        """Predict temperatures in Kelvin for ordered (x, y, z, t) samples."""

    @abstractmethod
    def status(self) -> ModelStatus:
        """Return the current ModelStatus snapshot."""
