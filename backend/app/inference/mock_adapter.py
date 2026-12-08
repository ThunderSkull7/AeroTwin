"""Deterministic placeholder inference adapter for Week 1/isolated testing."""

from __future__ import annotations

import math
from collections.abc import Sequence

from backend.app.inference.base import BaseModelAdapter
from backend.app.inference.types import InferenceExecutionError, ModelState, ModelStatus

# Reference turbine_blade.stl bounds from docs/mathematics/notation_and_parameters.md
_X_MIN, _X_MAX = -0.067045, 0.001000
_Y_MIN, _Y_MAX = -0.000997, 0.038000
_Z_MIN, _Z_MAX = 0.000000, 0.020000
_T_MAX = 10.0
_T_BASE_K = 300.0
_T_SPAN_K = 900.0


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


class MockPINNAdapter(BaseModelAdapter):
    """Clearly labelled mock predictor matching the (x, y, z, t) -> T contract.

    Never presents placeholder values as trained PINN outputs.
    """

    is_mock: bool = True

    def __init__(self, device: str = "cpu", version: str = "mock-v1") -> None:
        self._device = device
        self._version = version

    def load(self) -> None:
        """Placeholder adapter requires no external artifact."""

    def predict(self, coordinates: Sequence[Sequence[float]]) -> list[float]:
        """Return deterministic placeholder temperatures in [300.0, 1200.0] K."""
        if not coordinates:
            raise InferenceExecutionError("Coordinate batch for mock inference cannot be empty.")

        predictions: list[float] = []
        for idx, row in enumerate(coordinates):
            if len(row) != 4:
                raise InferenceExecutionError(
                    f"Coordinate row {idx} must have 4 values [x, y, z, t], got {len(row)}."
                )
            x, y, z, t = (float(v) for v in row)
            if not all(math.isfinite(v) for v in (x, y, z, t)):
                raise InferenceExecutionError(
                    f"Coordinate row {idx} contains non-finite values."
                )

            x_norm = _clamp01((x - _X_MIN) / (_X_MAX - _X_MIN))
            y_norm = _clamp01((y - _Y_MIN) / (_Y_MAX - _Y_MIN))
            z_norm = _clamp01((z - _Z_MIN) / (_Z_MAX - _Z_MIN))
            t_norm = _clamp01(t / _T_MAX)

            # Smooth mock transient warming from root (z=0) toward tip/leading edge over 0-10 s.
            transient = 1.0 - math.exp(-2.2 * t_norm)
            spatial = 0.45 + 0.35 * z_norm + 0.12 * (1.0 - x_norm) + 0.08 * math.sin(math.pi * y_norm)
            temp_k = _T_BASE_K + _T_SPAN_K * transient * _clamp01(spatial)
            predictions.append(round(temp_k, 4))

        return predictions

    def status(self) -> ModelStatus:
        return ModelStatus(
            state=ModelState.NOT_LOADED,
            mode="mock",
            checkpoint=None,
            device=self._device,
            version=self._version,
        )
