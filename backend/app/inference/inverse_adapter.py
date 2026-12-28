"""Adapter boundary for the optional inverse thermal-conductivity PINN.

This module imports the trainer lazily when inverse execution is explicitly
enabled. It uses the committed geometry-validated collocation bundle and fails
closed when either dependency is unavailable. Scientific/runtime approval is
still required before enabling the feature in a deployment.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol


class InverseAdapterUnavailable(RuntimeError):
    """Raised when the trainer or approved collocation source is unavailable."""


class InverseAdapterBusy(RuntimeError):
    """Raised when another inverse training operation is already running."""


class CollocationSampler(Protocol):
    def __call__(
        self, observations: Sequence[dict[str, Any]], *, device: str
    ) -> Sequence[Sequence[float]]:
        """Return physical (x, y, z, t) points inside the approved blade domain."""


class InverseTrainer(Protocol):
    def __call__(self, sensor_coords: Any, sensor_temps_k: Any,
                 collocation_coords: Any, **kwargs: Any) -> dict[str, Any]: ...



def build_inverse_adapter(
    *,
    enabled: bool,
    collocation_path: str,
    device: str = "cpu",
    collocation_count: int = 1024,
    logger: Any = None,
) -> "InversePINNAdapter | None":
    """Configure the real trainer only when explicitly enabled and importable."""
    if not enabled:
        return None
    try:
        from pinn.inverse import train_inverse_pinn
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        from backend.app.inference.inverse_collocation import (
            NpzInteriorCollocationSampler,
        )
        sampler = NpzInteriorCollocationSampler(
            collocation_path,
            count=collocation_count,
        )
        return InversePINNAdapter(
            trainer=train_inverse_pinn,
            collocation_sampler=sampler,
            device=device,
        )
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        if logger is not None:
            logger.warning("Inverse PINN adapter is not ready: %s", exc)
        return None

class InversePINNAdapter:
    """Convert validated observations to tensors and invoke an injected trainer.

    Coordinates passed to the trainer remain in physical units; the trainer
    must normalize them using its own approved coordinate transform.
    """

    is_mock = False

    def __init__(
        self,
        *,
        trainer: InverseTrainer | None,
        collocation_sampler: CollocationSampler | None,
        device: str = "cpu",
    ) -> None:
        if device not in {"cpu", "cuda"}:
            raise ValueError("Inverse PINN device must be 'cpu' or 'cuda'.")
        self.trainer = trainer
        self.collocation_sampler = collocation_sampler
        self.device = device
        # The trainer calls torch.manual_seed and uses process-global RNG state.
        # Serialize training calls to avoid concurrent jobs perturbing each other.
        self._training_lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        ready = self.trainer is not None and self.collocation_sampler is not None
        return {
            "ready": ready,
            "mode": "real" if ready else "unavailable",
            "device": self.device,
            "reason": None if ready else (
                "An approved inverse trainer and geometry-aware collocation "
                "sampler must both be configured."
            ),
        }

    def estimate(
        self,
        observations: Sequence[dict[str, Any]],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        if self.trainer is None or self.collocation_sampler is None:
            raise InverseAdapterUnavailable(
                "Inverse trainer or approved collocation sampler is unavailable."
            )

        try:
            import torch
        except ImportError as exc:
            raise InverseAdapterUnavailable(
                "PyTorch is required for inverse PINN execution."
            ) from exc

        sensor_rows = [
            [item["x"], item["y"], item["z"], item["t"]]
            for item in observations
        ]
        sensor_temperatures = [item["sensor_temperature"] for item in observations]
        collocation_rows = self.collocation_sampler(observations, device=self.device)

        if not collocation_rows:
            raise ValueError("The collocation sampler returned no points.")

        sensor_coords = torch.tensor(sensor_rows, dtype=torch.float32, device=self.device)
        sensor_temps = torch.tensor(sensor_temperatures, dtype=torch.float32, device=self.device)
        collocation_coords = torch.tensor(
            collocation_rows, dtype=torch.float32, device=self.device
        )

        if (
            collocation_coords.ndim != 2
            or collocation_coords.shape[1] != 4
            or not torch.isfinite(collocation_coords).all().item()
        ):
            raise ValueError(
                "Collocation sampler must return finite physical (x, y, z, t) rows."
            )

        # Do not accumulate an unbounded queue of expensive training calls in
        # the ASGI worker pool. One process runs one inverse fit at a time.
        if not self._training_lock.acquire(blocking=False):
            raise InverseAdapterBusy(
                "An inverse training operation is already running. Retry later."
            )
        try:
            raw = self.trainer(
                sensor_coords,
                sensor_temps,
                collocation_coords,
                initial_k_w_mk=config["initial_k"],
                epochs=config["epochs"],
                coords_are_normalized=False,
            )
        finally:
            self._training_lock.release()
        return self._public_result(raw)

    @staticmethod
    def _finite_number(value: Any, field: str, *, allow_none: bool = False) -> float | None:
        if value is None and allow_none:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Trainer result '{field}' must be a finite number.")
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise ValueError(f"Trainer result '{field}' must be finite.") from None
        if not math.isfinite(number):
            raise ValueError(f"Trainer result '{field}' must be finite.")
        return number

    @classmethod
    def _public_result(cls, raw: Any) -> dict[str, Any]:
        if not isinstance(raw, dict):
            raise ValueError("Inverse trainer must return a dictionary.")

        recovered = raw.get("recovered_parameters")
        metrics = raw.get("metrics")
        if not isinstance(recovered, dict) or not isinstance(metrics, dict):
            raise ValueError("Inverse trainer result is missing parameter or metric objects.")

        k_value = cls._finite_number(
            recovered.get("thermal_conductivity"), "thermal_conductivity"
        )
        alpha_value = cls._finite_number(
            recovered.get("thermal_diffusivity"), "thermal_diffusivity"
        )
        if not 5.0 < k_value < 40.0:
            raise ValueError("Recovered thermal conductivity is outside (5.0, 40.0).")
        if alpha_value <= 0:
            raise ValueError("Recovered thermal diffusivity must be positive.")
        expected_alpha = k_value / (8190.0 * 435.0)
        if not math.isclose(alpha_value, expected_alpha, rel_tol=1e-4, abs_tol=1e-12):
            raise ValueError(
                "Recovered thermal diffusivity is inconsistent with conductivity, "
                "density, and specific heat."
            )

        public_metrics = {
            name: cls._finite_number(metrics.get(name), name, allow_none=name in {"bc_error", "ic_error"})
            for name in ("sensor_mse", "pde_residual_mse", "bc_error", "ic_error")
        }
        if public_metrics["sensor_mse"] < 0 or public_metrics["pde_residual_mse"] < 0:
            raise ValueError("Inverse PINN MSE metrics cannot be negative.")

        elapsed_ms = cls._finite_number(raw.get("elapsed_ms"), "elapsed_ms")
        if elapsed_ms < 0:
            raise ValueError("Trainer elapsed_ms cannot be negative.")

        epochs_completed = raw.get("history")
        if not isinstance(epochs_completed, list) or not epochs_completed:
            raise ValueError("Inverse trainer must return non-empty training history.")
        last = epochs_completed[-1]
        step = last.get("step") if isinstance(last, dict) else None
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError("Inverse trainer history must end with a positive step.")

        # Intentionally omit raw['model'] and raw['history']; they are not API data.
        return {
            "recovered_parameters": {
                "thermal_conductivity": k_value,
                "thermal_diffusivity": alpha_value,
            },
            "fixed_parameters": {
                "density": 8190.0,
                "specific_heat": 435.0,
            },
            "metrics": public_metrics,
            "epochs_completed": step,
            "execution_time_ms": elapsed_ms,
            "convergence_status": "completed",
            "model_mode": "real",
        }
