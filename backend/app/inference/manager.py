
"""Lifecycle manager coordinating real benchmark loading, fallback, and inference."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from backend.app.inference.base import BaseModelAdapter
from backend.app.inference.mock_adapter import MockPINNAdapter
from backend.app.inference.physical_benchmark_adapter import PhysicalBenchmarkAdapter
from backend.app.inference.types import (
    InferenceExecutionError,
    InferenceResult,
    ModelState,
    ModelStatus,
    ModelUnavailableError,
)

TEMPERATURE_SANITY_MIN_K = 200.0
TEMPERATURE_SANITY_MAX_K = 2000.0

AdapterLoader = Callable[[Path, str], BaseModelAdapter]


def _default_checkpoint_loader(
    checkpoint_path: Path,
    device: str,
) -> BaseModelAdapter:
    """Create the adapter for the AeroTwin physical benchmark checkpoint."""
    return PhysicalBenchmarkAdapter(
        checkpoint_path=checkpoint_path,
        device=device,
    )


class ModelManager:
    """Manage model loading, mock fallback, and safe inference."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cpu",
        allow_mock_fallback: bool = True,
        loader_fn: AdapterLoader | None = None,
        mock_adapter: BaseModelAdapter | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._model_path = Path(model_path) if model_path else None
        self._device = device
        self._allow_mock_fallback = allow_mock_fallback
        self._loader_fn = loader_fn or _default_checkpoint_loader
        self._mock_adapter = mock_adapter or MockPINNAdapter(device=device)
        self._logger = logger or logging.getLogger("aerotwin.backend.inference")

        self._lock = threading.Lock()
        self._state = ModelState.NOT_LOADED
        self._adapter: BaseModelAdapter | None = None
        self._error_message: str | None = None

    @property
    def state(self) -> ModelState:
        """Return the current lifecycle state."""
        with self._lock:
            return self._state

    def load_model(
        self,
        model_path: str | Path | None = None,
    ) -> ModelStatus:
        """Load the configured model, capturing failures without crashing."""
        with self._lock:
            target = (
                Path(model_path)
                if model_path is not None
                else self._model_path
            )

            if target is None:
                self._state = ModelState.NOT_LOADED
                self._adapter = None
                self._error_message = None
                return self.get_status()

            self._model_path = target
            self._state = ModelState.LOADING
            self._adapter = None
            self._error_message = None

            try:
                if not target.is_file():
                    raise FileNotFoundError(
                        f"Configured model artifact was not found: {target.name}"
                    )

                adapter = self._loader_fn(target, self._device)
                adapter.load()

            except Exception as exc:
                self._logger.warning(
                    "Model load failed for %s: %s",
                    target.name,
                    exc,
                )
                self._state = ModelState.FAILED
                self._adapter = None
                self._error_message = str(exc)
                return self.get_status()

            self._adapter = adapter
            self._state = ModelState.READY
            self._error_message = None

            return self.get_status()

    def get_status(self) -> ModelStatus:
        """Return the current model and fallback status."""
        checkpoint_name = (
            self._model_path.name
            if self._model_path is not None
            else None
        )

        if self._state == ModelState.READY and self._adapter is not None:
            adapter_status = self._adapter.status()

            return ModelStatus(
                state=ModelState.READY,
                mode="mock" if self._adapter.is_mock else "real",
                checkpoint=adapter_status.checkpoint or checkpoint_name,
                device=adapter_status.device,
                version=adapter_status.version,
                error_message=None,
            )

        if self._allow_mock_fallback:
            mock_status = self._mock_adapter.status()

            return ModelStatus(
                state=self._state,
                mode="mock",
                checkpoint=checkpoint_name,
                device=self._device,
                version=mock_status.version,
                error_message=self._error_message,
            )

        return ModelStatus(
            state=self._state,
            mode="unavailable",
            checkpoint=checkpoint_name,
            device=self._device,
            version=None,
            error_message=self._error_message,
        )

    def predict(
        self,
        coordinates: Sequence[Sequence[float]],
        allow_mock: bool | None = None,
    ) -> InferenceResult:
        """Run inference safely while preventing concurrent model reloads."""
        with self._lock:
            use_mock_fallback = (
                self._allow_mock_fallback
                if allow_mock is None
                else allow_mock
            )

            if self._state == ModelState.READY and self._adapter is not None:
                adapter = self._adapter
                raw_outputs = self._run_adapter(adapter, coordinates)

                return InferenceResult(
                    temperatures_k=raw_outputs,
                    is_mock=adapter.is_mock,
                    model_status=self.get_status(),
                )

            if use_mock_fallback:
                raw_outputs = self._run_adapter(
                    self._mock_adapter,
                    coordinates,
                )

                status = ModelStatus(
                    state=self._state,
                    mode="mock",
                    checkpoint=checkpoint_name_or_none(self._model_path),
                    device=self._device,
                    version=self._mock_adapter.status().version,
                    error_message=self._error_message,
                )

                return InferenceResult(
                    temperatures_k=raw_outputs,
                    is_mock=True,
                    model_status=status,
                )

            status = ModelStatus(
                state=self._state,
                mode="unavailable",
                checkpoint=checkpoint_name_or_none(self._model_path),
                device=self._device,
                version=None,
                error_message=self._error_message,
            )

            raise ModelUnavailableError(
                "Trained PINN model is not ready and mock inference is disabled.",
                status=status,
            )

    def _run_adapter(
        self,
        adapter: BaseModelAdapter,
        coordinates: Sequence[Sequence[float]],
    ) -> list[float]:
        """Run adapter and validate output count and Kelvin range."""
        try:
            outputs = adapter.predict(coordinates)

        except InferenceExecutionError:
            raise

        except Exception as exc:
            self._logger.exception("Inference execution failed")
            raise InferenceExecutionError(
                "Model inference execution failed."
            ) from exc

        try:
            output_count = len(outputs)
        except (TypeError, AttributeError) as exc:
            raise InferenceExecutionError(
                "Inference adapter must return a sized sequence of temperatures."
            ) from exc

        if output_count != len(coordinates):
            raise InferenceExecutionError(
                f"Inference output count ({output_count}) does not match "
                f"input count ({len(coordinates)})."
            )

        validated: list[float] = []

        for index, value in enumerate(outputs):
            if isinstance(value, bool):
                raise InferenceExecutionError(
                    f"Inference produced a non-numeric temperature at index {index}."
                )
            try:
                temperature = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InferenceExecutionError(
                    f"Inference produced an invalid temperature at index {index}."
                ) from exc

            if not math.isfinite(temperature):
                raise InferenceExecutionError(
                    f"Inference produced non-finite temperature at index {index}."
                )

            if not (
                TEMPERATURE_SANITY_MIN_K
                <= temperature
                <= TEMPERATURE_SANITY_MAX_K
            ):
                raise InferenceExecutionError(
                    f"Inference produced out-of-range temperature "
                    f"({temperature} K) at index {index}; expected "
                    f"[{TEMPERATURE_SANITY_MIN_K}, "
                    f"{TEMPERATURE_SANITY_MAX_K}] K."
                )

            validated.append(temperature)

        return validated


def checkpoint_name_or_none(path: Path | None) -> str | None:
    """Return a checkpoint filename when configured."""
    return path.name if path is not None else None
