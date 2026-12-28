"""Validation for inverse thermal-conductivity estimation requests."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any


SENSOR_ID_PATTERN = re.compile(r"^sensor_[0-9]{3}$")
COORDINATE_BOUNDS = {
    "x": (-0.067045, 0.001),
    "y": (-0.000997, 0.038),
    "z": (0.0, 0.020),
    "t": (0.0, 10.0),
}
TEMPERATURE_BOUNDS_K = (200.0, 2000.0)
CONDUCTIVITY_BOUNDS = (5.0, 40.0)
DENSITY_KG_M3 = 8190.0
SPECIFIC_HEAT_J_KG_K = 435.0
MAX_INVERSE_OBSERVATIONS = 10_000
MAX_INVERSE_EPOCHS = 5_000

OBSERVATION_KEYS = frozenset(
    {"sensor_id", "x", "y", "z", "t", "sensor_temperature"}
)
REQUEST_KEYS = frozenset({"observations", "config"})
CONFIG_KEYS = frozenset({"initial_k", "epochs"})


class InversePayloadValidationError(ValueError):
    """Raised when an inverse request violates its public API contract."""

    def __init__(self, message: str, *, details: list[dict[str, str]] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or []


@dataclass(frozen=True)
class ValidatedInverseRequest:
    """Validated request values passed to the inverse-model adapter."""

    observations: tuple[dict[str, Any], ...]
    initial_k: float
    epochs: int


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InversePayloadValidationError(
            f"Field '{field}' must be a finite number.",
            details=[{"field": field, "reason": "must_be_finite_number"}],
        )
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise InversePayloadValidationError(
            f"Field '{field}' must be a finite number.",
            details=[{"field": field, "reason": "must_be_finite"}],
        ) from None
    if not math.isfinite(result):
        raise InversePayloadValidationError(
            f"Field '{field}' must be finite (NaN/Infinity are not allowed).",
            details=[{"field": field, "reason": "must_be_finite"}],
        )
    return result


def validate_inverse_payload(payload: Any) -> ValidatedInverseRequest:
    """Validate the documented sensor observations and optimization config."""
    if not isinstance(payload, dict):
        raise InversePayloadValidationError("Request body must be a JSON object.")

    extra = sorted(set(payload) - REQUEST_KEYS)
    missing = sorted(REQUEST_KEYS - set(payload))
    if extra:
        raise InversePayloadValidationError(
            f"Unsupported request field '{extra[0]}'.",
            details=[{"field": extra[0], "reason": "unexpected_field"}],
        )
    if missing:
        raise InversePayloadValidationError(
            f"Missing required request field '{missing[0]}'.",
            details=[{"field": missing[0], "reason": "missing_required"}],
        )

    raw_observations = payload["observations"]
    if not isinstance(raw_observations, list) or not raw_observations:
        raise InversePayloadValidationError(
            "Field 'observations' must be a non-empty array.",
            details=[{"field": "observations", "reason": "must_be_non_empty_array"}],
        )

    if len(raw_observations) > MAX_INVERSE_OBSERVATIONS:
        raise InversePayloadValidationError(
            f"Field 'observations' cannot contain more than {MAX_INVERSE_OBSERVATIONS} records.",
            details=[{"field": "observations", "reason": "exceeds_maximum", "maximum": str(MAX_INVERSE_OBSERVATIONS)}],
        )

    observations: list[dict[str, Any]] = []
    for index, observation in enumerate(raw_observations):
        prefix = f"observations[{index}]"
        if not isinstance(observation, dict):
            raise InversePayloadValidationError(
                f"'{prefix}' must be an object.",
                details=[{"field": prefix, "reason": "must_be_object"}],
            )

        extra_observation = sorted(set(observation) - OBSERVATION_KEYS)
        missing_observation = sorted(OBSERVATION_KEYS - set(observation))
        if extra_observation:
            field = f"{prefix}.{extra_observation[0]}"
            raise InversePayloadValidationError(
                f"Unsupported field '{field}'.",
                details=[{"field": field, "reason": "unexpected_field"}],
            )
        if missing_observation:
            field = f"{prefix}.{missing_observation[0]}"
            raise InversePayloadValidationError(
                f"Missing required field '{field}'.",
                details=[{"field": field, "reason": "missing_required"}],
            )

        sensor_id = observation["sensor_id"]
        if not isinstance(sensor_id, str) or not SENSOR_ID_PATTERN.fullmatch(sensor_id):
            field = f"{prefix}.sensor_id"
            raise InversePayloadValidationError(
                f"Field '{field}' must match sensor_NNN.",
                details=[{"field": field, "reason": "invalid_sensor_id"}],
            )

        normalized: dict[str, Any] = {"sensor_id": sensor_id}
        for axis, (minimum, maximum) in COORDINATE_BOUNDS.items():
            field = f"{prefix}.{axis}"
            value = _number(observation[axis], field)
            if not minimum <= value <= maximum:
                raise InversePayloadValidationError(
                    f"Field '{field}' must be within [{minimum}, {maximum}].",
                    details=[{"field": field, "reason": "out_of_bounds"}],
                )
            normalized[axis] = value

        temperature = _number(
            observation["sensor_temperature"], f"{prefix}.sensor_temperature"
        )
        if not TEMPERATURE_BOUNDS_K[0] <= temperature <= TEMPERATURE_BOUNDS_K[1]:
            field = f"{prefix}.sensor_temperature"
            raise InversePayloadValidationError(
                f"Field '{field}' must be within [200.0, 2000.0] K.",
                details=[{"field": field, "reason": "out_of_bounds"}],
            )
        normalized["sensor_temperature"] = temperature
        observations.append(normalized)

    config = payload["config"]
    if not isinstance(config, dict):
        raise InversePayloadValidationError(
            "Field 'config' must be a JSON object.",
            details=[{"field": "config", "reason": "must_be_object"}],
        )

    extra_config = sorted(set(config) - CONFIG_KEYS)
    missing_config = sorted(CONFIG_KEYS - set(config))
    if extra_config:
        field = f"config.{extra_config[0]}"
        raise InversePayloadValidationError(
            f"Unsupported field '{field}'.",
            details=[{"field": field, "reason": "unexpected_field"}],
        )
    if missing_config:
        field = f"config.{missing_config[0]}"
        raise InversePayloadValidationError(
            f"Missing required field '{field}'.",
            details=[{"field": field, "reason": "missing_required"}],
        )

    initial_k = _number(config["initial_k"], "config.initial_k")
    if not CONDUCTIVITY_BOUNDS[0] < initial_k < CONDUCTIVITY_BOUNDS[1]:
        raise InversePayloadValidationError(
            "Field 'config.initial_k' must be strictly between 5.0 and 40.0 W/(m·K).",
            details=[{"field": "config.initial_k", "reason": "out_of_bounds"}],
        )

    epochs = config["epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= MAX_INVERSE_EPOCHS:
        raise InversePayloadValidationError(
            f"Field 'config.epochs' must be an integer between 1 and {MAX_INVERSE_EPOCHS}.",
            details=[{"field": "config.epochs", "reason": "out_of_bounds", "minimum": "1", "maximum": str(MAX_INVERSE_EPOCHS)}],
        )

    return ValidatedInverseRequest(
        observations=tuple(observations),
        initial_k=initial_k,
        epochs=epochs,
    )
