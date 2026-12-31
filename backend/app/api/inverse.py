"""Additive inverse thermal-conductivity (k) estimation endpoint for AeroTwin.

Backs `POST /api/v1/inverse/estimate` using `pinn.inverse.train_inverse_pinn`
without altering any existing forward contract (`/health`, `/api/v1/predict`,
`/api/v1/runs`, `/api/v1/runs/{run_id}`).
"""

from __future__ import annotations

import json
import logging
import math
import time
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.app.api.validation import (
    DOMAIN_BOUNDS as _SPATIAL_BOUNDS,
    TIME_MAX_S,
    TIME_MIN_S,
)

DOMAIN_BOUNDS = {
    **_SPATIAL_BOUNDS,
    "t": (TIME_MIN_S, TIME_MAX_S),
}
MAX_OBSERVATIONS = 2000
MAX_SYNC_EPOCHS = 50
TEMP_MIN_K = 200.0
TEMP_MAX_K = 2000.0
K_MIN_W_MK = 5.0
K_MAX_W_MK = 40.0
K_REFERENCE_W_MK = 11.4


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "code": code,
                "message": message,
                "details": details or [],
            }
        },
        status_code=status_code,
    )


def _is_real_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _validate_inverse_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")

    allowed_keys = {"observations", "initial_k_w_mk", "epochs", "learning_rate", "seed"}
    extra_keys = set(payload.keys()) - allowed_keys
    if extra_keys:
        raise ValueError(f"Unsupported top-level fields: {sorted(extra_keys)}.")

    observations = payload.get("observations")
    if not isinstance(observations, list) or not observations:
        raise ValueError("'observations' must be a non-empty list.")
    if len(observations) > MAX_OBSERVATIONS:
        raise ValueError(f"'observations' exceeds limit of {MAX_OBSERVATIONS}.")

    obs_coords: list[list[float]] = []
    obs_temps: list[float] = []
    obs_allowed = {"x", "y", "z", "t", "temperature_k"}

    for idx, row in enumerate(observations):
        if not isinstance(row, dict):
            raise ValueError(f"Observation {idx} must be an object.")
        extra_obs = set(row.keys()) - obs_allowed
        if extra_obs:
            raise ValueError(f"Observation {idx} has unsupported fields: {sorted(extra_obs)}.")

        coord_row: list[float] = []
        for axis in ("x", "y", "z", "t"):
            val = row.get(axis)
            if not _is_real_number(val):
                raise ValueError(f"Observation {idx} field '{axis}' must be a finite number.")
            fval = float(val)
            lo, hi = DOMAIN_BOUNDS[axis]
            if not (lo <= fval <= hi):
                raise ValueError(f"Observation {idx} '{axis}'={fval} outside [{lo}, {hi}].")
            coord_row.append(fval)

        temp_val = row.get("temperature_k")
        if not _is_real_number(temp_val):
            raise ValueError(f"Observation {idx} field 'temperature_k' must be a finite number.")
        ftemp = float(temp_val)
        if not (TEMP_MIN_K <= ftemp <= TEMP_MAX_K):
            raise ValueError(
                f"Observation {idx} 'temperature_k'={ftemp} outside [{TEMP_MIN_K}, {TEMP_MAX_K}] K."
            )
        obs_coords.append(coord_row)
        obs_temps.append(ftemp)

    initial_k = payload.get("initial_k_w_mk", 20.0)
    if not _is_real_number(initial_k) or not (K_MIN_W_MK < float(initial_k) < K_MAX_W_MK):
        raise ValueError(f"'initial_k_w_mk' must be strictly inside ({K_MIN_W_MK}, {K_MAX_W_MK}).")

    epochs = payload.get("epochs", 10)
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not (1 <= epochs <= MAX_SYNC_EPOCHS):
        raise ValueError(f"'epochs' must be an integer between 1 and {MAX_SYNC_EPOCHS}.")

    learning_rate = payload.get("learning_rate", 1e-3)
    if not _is_real_number(learning_rate) or not (1e-6 <= float(learning_rate) <= 0.1):
        raise ValueError("'learning_rate' must be between 1e-6 and 0.1.")

    seed = payload.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("'seed' must be an integer.")

    return {
        "obs_coords": obs_coords,
        "obs_temps": obs_temps,
        "initial_k_w_mk": float(initial_k),
        "epochs": epochs,
        "learning_rate": float(learning_rate),
        "seed": seed,
    }


async def estimate_inverse_conductivity(request: Request) -> JSONResponse:
    """Estimate thermal conductivity k [W/(m*K)] from sensor observations."""
    logger: logging.Logger = request.app.state.logger

    try:
        raw_body = await request.body()
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _error_response(400, "BAD_REQUEST", "Request body must be valid UTF-8 JSON.")

    try:
        validated = _validate_inverse_payload(payload)
    except ValueError as exc:
        return _error_response(422, "VALIDATION_ERROR", str(exc))

    try:
        import torch
        from pinn.inverse import train_inverse_pinn

        device = request.app.state.settings.model_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        obs_coords_t = torch.tensor(validated["obs_coords"], dtype=torch.float32, device=device)
        obs_temps_t = torch.tensor(validated["obs_temps"], dtype=torch.float32, device=device).reshape(-1, 1)

        t0 = time.perf_counter()
        result = train_inverse_pinn(
            sensor_coords=obs_coords_t,
            sensor_temps_k=obs_temps_t,
            collocation_coords=obs_coords_t,
            initial_k_w_mk=validated["initial_k_w_mk"],
            epochs=validated["epochs"],
            lr_net=validated["learning_rate"],
            seed=validated["seed"],
            coords_are_normalized=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        k_hat = float(result["k_estimate_w_mk"])
        alpha_hat = float(result["alpha_estimate_m2_s"])
        metrics = result.get("metrics", {})

        return JSONResponse(
            {
                "status": "success",
                "benchmark_label": "analytical_heat_benchmark_not_cfd",
                "observation_count": len(validated["obs_temps"]),
                "epochs_completed": validated["epochs"],
                "device": str(device),
                "elapsed_ms": round(elapsed_ms, 3),
                "k_hat_w_mk": k_hat,
                "k_reference_w_mk": K_REFERENCE_W_MK,
                "alpha_hat_m2_s": alpha_hat,
                "metrics": {
                    "sensor_mse_k2": metrics.get("sensor_mse"),
                    "pde_residual_mse_k2_s2": metrics.get("pde_residual_mse"),
                    "bc_error_k2": metrics.get("bc_error"),
                    "ic_error_k2": metrics.get("ic_error"),
                    "total_loss": metrics.get("total_loss"),
                },
            },
            status_code=200,
        )
    except Exception:
        logger.exception("Inverse conductivity estimation failed.")
        return _error_response(500, "INVERSE_ERROR", "Inverse conductivity estimation failed.")
