
"""Inference adapter for AeroTwin's physically scaled heat benchmark."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backend.app.inference.base import BaseModelAdapter
from backend.app.inference.types import (
    InferenceExecutionError,
    ModelState,
    ModelStatus,
)
from pinn.model import AeroTwinModel


class PhysicalBenchmarkAdapter(BaseModelAdapter):
    """Load the physical heat benchmark and predict temperatures in Kelvin."""

    is_mock = False

    EXPECTED_MODEL = "AeroTwinModel"
    EXPECTED_VERSION = 2

    TEMPERATURE_MIN_K = 300.0
    TEMPERATURE_MAX_K = 1300.0

    EXPECTED_BOUNDS = {
        "x": [-0.067045, 0.001],
        "y": [-0.000997, 0.038],
        "z": [0.0, 0.02],
        "t": [0.0, 10.0],
    }

    EXPECTED_METADATA = {
        "model_name": EXPECTED_MODEL,
        "checkpoint_version": EXPECTED_VERSION,
        "input_features": ["x", "y", "z", "t"],
        "input_normalization": "[-1, 1]",
        "output_quantity": "normalized_temperature",
        "temperature_reference_k": 800.0,
        "temperature_scale_k": 500.0,
        "temperature_range_k": [300.0, 1300.0],
        "coordinate_bounds": EXPECTED_BOUNDS,
        "material": "Inconel 718 reference at 298 K",
    }

    EXPECTED_DIFFUSIVITY = 3.2e-6

    def __init__(
        self,
        checkpoint_path: Path,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")

        if device not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported inference device: {device}")

        self.device = torch.device(device)
        self.model: AeroTwinModel | None = None
        self.metadata: dict[str, Any] = {}

    def _validate_checkpoint(self, checkpoint: Any) -> None:
        """Verify checkpoint structure and physical metadata."""

        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must contain a dictionary.")

        for key, expected in self.EXPECTED_METADATA.items():
            actual = checkpoint.get(key)

            if actual != expected:
                raise ValueError(
                    f"Incompatible checkpoint metadata for '{key}'. "
                    f"Expected {expected!r}, received {actual!r}."
                )

        diffusivity = checkpoint.get(
            "thermal_diffusivity_m2_s"
        )

        if (
            isinstance(diffusivity, bool)
            or not isinstance(diffusivity, (int, float))
            or not math.isfinite(float(diffusivity))
            or not math.isclose(
                float(diffusivity),
                self.EXPECTED_DIFFUSIVITY,
                rel_tol=1e-9,
            )
        ):
            raise ValueError(
                "Checkpoint thermal diffusivity is incompatible."
            )

        state_dict = checkpoint.get("model_state_dict")

        if not isinstance(state_dict, dict) or not state_dict:
            raise ValueError(
                "Checkpoint is missing a valid model_state_dict."
            )

    def load(self) -> None:
        """Load the trained model and validate its checkpoint."""

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=True,
            )

            self._validate_checkpoint(checkpoint)

            model = AeroTwinModel().to(self.device)

            model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=True,
            )

            model.eval()

        except Exception as exc:
            self.model = None
            self.metadata = {}

            raise RuntimeError(
                f"Could not load physical benchmark checkpoint: {exc}"
            ) from exc

        self.model = model
        self.metadata = checkpoint

    @staticmethod
    def _normalize(
        value: float,
        lower: float,
        upper: float,
    ) -> float:
        """Normalize a physical value into the range [-1, 1]."""

        if upper <= lower:
            raise ValueError("Invalid normalization bounds.")

        return (2.0 * value - (upper + lower)) / (upper - lower)

    def predict(
        self,
        coordinates: Sequence[Sequence[float]],
    ) -> list[float]:
        """Predict temperatures for ordered (x, y, z, t) coordinates.

        Uses vectorized NumPy validation and affine normalization on the fast
        path, falling back to detailed per-row diagnostics on invalid inputs.
        """

        if self.model is None:
            raise InferenceExecutionError(
                "Physical benchmark model has not been loaded."
            )

        if not coordinates:
            raise InferenceExecutionError(
                "Prediction batch cannot be empty."
            )

        bounds = self.metadata["coordinate_bounds"]
        keys = ("x", "y", "z", "t")
        lowers = np.array([bounds[k][0] for k in keys], dtype=np.float64)
        uppers = np.array([bounds[k][1] for k in keys], dtype=np.float64)
        if np.any(uppers <= lowers):
            raise ValueError("Invalid normalization bounds.")

        normalized_array: np.ndarray | None = None
        try:
            raw_array = np.asarray(coordinates, dtype=np.float64)
            if raw_array.ndim == 2 and raw_array.shape[1] == 4:
                if np.all(np.isfinite(raw_array)):
                    if np.all(raw_array >= lowers) and np.all(raw_array <= uppers):
                        normalized_array = (
                            (2.0 * raw_array - (uppers + lowers)) / (uppers - lowers)
                        ).astype(np.float32)
        except (TypeError, ValueError, OverflowError):
            normalized_array = None

        if normalized_array is None:
            # Slow diagnostic path preserving exact per-row error messages
            normalized_rows: list[list[float]] = []
            for index, row in enumerate(coordinates):
                if len(row) != 4:
                    raise InferenceExecutionError(
                        f"Coordinate row {index} must contain x, y, z, and t."
                    )

                try:
                    x, y, z, t = (float(value) for value in row)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise InferenceExecutionError(
                        f"Coordinate row {index} contains invalid values."
                    ) from exc

                if not all(math.isfinite(v) for v in (x, y, z, t)):
                    raise InferenceExecutionError(
                        f"Coordinate row {index} contains non-finite values."
                    )

                values = {"x": x, "y": y, "z": z, "t": t}
                normalized_row = []
                for key, value in values.items():
                    lower, upper = bounds[key]
                    if not lower <= value <= upper:
                        raise InferenceExecutionError(
                            f"Coordinate {key}={value} is outside "
                            f"[{lower}, {upper}]."
                        )
                    normalized_row.append(
                        self._normalize(value, lower, upper)
                    )
                normalized_rows.append(normalized_row)

            normalized_array = np.asarray(normalized_rows, dtype=np.float32)

        expected_count = int(normalized_array.shape[0])
        reference = float(self.metadata["temperature_reference_k"])
        scale = float(self.metadata["temperature_scale_k"])

        try:
            inputs = torch.from_numpy(normalized_array).to(
                device=self.device,
                dtype=torch.float32,
            )

            with torch.inference_mode():
                output = self.model(inputs).reshape(-1)

            if output.numel() != expected_count:
                raise InferenceExecutionError(
                    "Model output count does not match input count."
                )

            pred_array = output.detach().cpu().numpy().astype(np.float64, copy=False)
            pred_array = reference + scale * pred_array

        except InferenceExecutionError:
            raise

        except Exception as exc:
            raise InferenceExecutionError(
                f"Physical benchmark inference failed: {exc}"
            ) from exc

        if not np.all(np.isfinite(pred_array)):
            bad_idx = int(np.argmax(~np.isfinite(pred_array)))
            raise InferenceExecutionError(
                f"Non-finite temperature at prediction {bad_idx}."
            )

        out_of_range = (pred_array < self.TEMPERATURE_MIN_K) | (
            pred_array > self.TEMPERATURE_MAX_K
        )
        if np.any(out_of_range):
            bad_idx = int(np.argmax(out_of_range))
            raise InferenceExecutionError(
                f"Prediction {float(pred_array[bad_idx]):.3f} K is outside "
                f"[{self.TEMPERATURE_MIN_K}, "
                f"{self.TEMPERATURE_MAX_K}] K."
            )

        return pred_array.tolist()

    def status(self) -> ModelStatus:
        """Return the current physical model status."""

        return ModelStatus(
            state=ModelState.READY,
            mode="real",
            checkpoint=self.checkpoint_path.name,
            device=str(self.device),
            version="physical-benchmark-v2",
        )
