
"""Request payload and coordinate validation for AeroTwin predictions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

MAX_BATCH_SIZE = 20000

TIME_MIN_S = 0.0
TIME_MAX_S = 10.0

# Physical domain bounds in metres.
# Slightly adjusted X and Y minimums accommodate STL floating-point precision.
DOMAIN_BOUNDS: dict[str, tuple[float, float]] = {
    "x": (-0.0670455, 0.001000),
    "y": (-0.0009973, 0.038000),
    "z": (0.000000, 0.020000),
}

COORD_KEYS = ("x", "y", "z", "t")

ALLOWED_TOP_LEVEL_KEYS = frozenset(
    (*COORD_KEYS, "coordinates", "options")
)

ALLOWED_COORD_KEYS = frozenset(COORD_KEYS)

ALLOWED_OPTION_KEYS = frozenset(
    ("allow_mock", "enforce_domain_bounds")
)


class PayloadValidationError(Exception):
    """Raised when a prediction request payload fails validation."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 422,
        code: str = "VALIDATION_ERROR",
        details: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or []


@dataclass(frozen=True)
class ValidatedPredictionRequest:
    """Validated prediction request ready for inference."""

    mode: str
    coordinates: tuple[tuple[float, float, float, float], ...]
    allow_mock: bool = True
    enforce_domain_bounds: bool = True


def _validate_number(value: Any, field: str) -> float:
    """Validate that a value is a finite numeric value."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PayloadValidationError(
            f"Field '{field}' must be a finite number.",
            details=[
                {
                    "field": field,
                    "reason": "must_be_finite_number",
                }
            ],
        )

    try:
        numeric = float(value)
    except (OverflowError, ValueError):
        raise PayloadValidationError(
            f"Field '{field}' must be finite.",
            details=[{"field": field, "reason": "must_be_finite"}],
        ) from None

    if not math.isfinite(numeric):
        raise PayloadValidationError(
            f"Field '{field}' must be finite (NaN/Infinity not allowed).",
            details=[
                {
                    "field": field,
                    "reason": "must_be_finite",
                }
            ],
        )

    return numeric


def _validate_point(
    point: Any,
    *,
    prefix: str,
    enforce_domain_bounds: bool,
) -> tuple[float, float, float, float]:
    """Validate one spatial coordinate and its time value."""

    if not isinstance(point, dict):
        raise PayloadValidationError(
            f"Coordinate entry '{prefix or 'body'}' must be a JSON object.",
            details=[
                {
                    "field": prefix or "body",
                    "reason": "must_be_object",
                }
            ],
        )

    if prefix:
        extra_keys = sorted(set(point.keys()) - ALLOWED_COORD_KEYS)

        if extra_keys:
            field_name = f"{prefix}.{extra_keys[0]}"

            raise PayloadValidationError(
                f"Unsupported field '{field_name}'.",
                details=[
                    {
                        "field": field_name,
                        "reason": "unexpected_field",
                    }
                ],
            )

    values: dict[str, float] = {}

    for key in COORD_KEYS:
        field_name = f"{prefix}.{key}" if prefix else key

        if key not in point:
            raise PayloadValidationError(
                f"Missing required field '{field_name}'.",
                details=[
                    {
                        "field": field_name,
                        "reason": "missing_required",
                    }
                ],
            )

        values[key] = _validate_number(
            point[key],
            field_name,
        )

    # Validate simulation time.
    t_val = values["t"]

    if t_val < TIME_MIN_S or t_val > TIME_MAX_S:
        t_field = f"{prefix}.t" if prefix else "t"

        raise PayloadValidationError(
            f"Field '{t_field}' must be within "
            f"[{TIME_MIN_S}, {TIME_MAX_S}] seconds.",
            details=[
                {
                    "field": t_field,
                    "reason": "out_of_time_window",
                }
            ],
        )

    # Validate physical spatial boundaries.
    if enforce_domain_bounds:
        for axis, (low, high) in DOMAIN_BOUNDS.items():
            value = values[axis]

            if value < low or value > high:
                axis_field = (
                    f"{prefix}.{axis}" if prefix else axis
                )

                raise PayloadValidationError(
                    f"Field '{axis_field}' must be within "
                    f"[{low}, {high}] m.",
                    details=[
                        {
                            "field": axis_field,
                            "reason": "out_of_domain_bounds",
                        }
                    ],
                )

    return (
        values["x"],
        values["y"],
        values["z"],
        values["t"],
    )


def _parse_options(
    raw_options: Any,
) -> tuple[bool, bool]:
    """Validate optional prediction settings."""

    if raw_options is None:
        return True, True

    if not isinstance(raw_options, dict):
        raise PayloadValidationError(
            "Field 'options' must be a JSON object.",
            details=[
                {
                    "field": "options",
                    "reason": "must_be_object",
                }
            ],
        )

    extra_option_keys = sorted(
        set(raw_options.keys()) - ALLOWED_OPTION_KEYS
    )

    if extra_option_keys:
        field_name = f"options.{extra_option_keys[0]}"

        raise PayloadValidationError(
            f"Unsupported field '{field_name}'.",
            details=[
                {
                    "field": field_name,
                    "reason": "unexpected_field",
                }
            ],
        )

    allow_mock = raw_options.get("allow_mock", True)

    if not isinstance(allow_mock, bool):
        raise PayloadValidationError(
            "Field 'options.allow_mock' must be a boolean.",
            details=[
                {
                    "field": "options.allow_mock",
                    "reason": "must_be_boolean",
                }
            ],
        )

    enforce_domain_bounds = raw_options.get(
        "enforce_domain_bounds",
        True,
    )

    if not isinstance(enforce_domain_bounds, bool):
        raise PayloadValidationError(
            "Field 'options.enforce_domain_bounds' must be a boolean.",
            details=[
                {
                    "field": "options.enforce_domain_bounds",
                    "reason": "must_be_boolean",
                }
            ],
        )

    return allow_mock, enforce_domain_bounds


def validate_prediction_payload(
    payload: Any,
) -> ValidatedPredictionRequest:
    """Validate a parsed JSON prediction payload."""

    if not isinstance(payload, dict):
        raise PayloadValidationError(
            "Request body must be a JSON object.",
            status_code=400,
            code="BAD_REQUEST",
            details=[
                {
                    "field": "body",
                    "reason": "must_be_object",
                }
            ],
        )

    extra_top_keys = sorted(
        set(payload.keys()) - ALLOWED_TOP_LEVEL_KEYS
    )

    if extra_top_keys:
        raise PayloadValidationError(
            f"Unsupported field '{extra_top_keys[0]}'.",
            details=[
                {
                    "field": extra_top_keys[0],
                    "reason": "unexpected_field",
                }
            ],
        )

    allow_mock, enforce_domain_bounds = _parse_options(
        payload.get("options")
    )

    has_single = any(
        key in payload for key in COORD_KEYS
    )

    has_batch = "coordinates" in payload

    if has_single and has_batch:
        raise PayloadValidationError(
            "Provide either top-level (x, y, z, t) "
            "or 'coordinates', not both.",
            details=[
                {
                    "field": "coordinates",
                    "reason": "mutually_exclusive",
                }
            ],
        )

    if not has_single and not has_batch:
        raise PayloadValidationError(
            "Request must provide either top-level "
            "(x, y, z, t) or 'coordinates'.",
            details=[
                {
                    "field": "body",
                    "reason": "missing_coordinates",
                }
            ],
        )

    # Single-point prediction.
    if has_single:
        coordinate = _validate_point(
            payload,
            prefix="",
            enforce_domain_bounds=enforce_domain_bounds,
        )

        return ValidatedPredictionRequest(
            mode="single",
            coordinates=(coordinate,),
            allow_mock=allow_mock,
            enforce_domain_bounds=enforce_domain_bounds,
        )

    # Batch prediction.
    raw_coordinates = payload["coordinates"]

    if not isinstance(raw_coordinates, list):
        raise PayloadValidationError(
            "Field 'coordinates' must be an array "
            "of coordinate objects.",
            details=[
                {
                    "field": "coordinates",
                    "reason": "must_be_array",
                }
            ],
        )

    if (
        len(raw_coordinates) == 0
        or len(raw_coordinates) > MAX_BATCH_SIZE
    ):
        raise PayloadValidationError(
            f"Field 'coordinates' must contain between "
            f"1 and {MAX_BATCH_SIZE} items.",
            details=[
                {
                    "field": "coordinates",
                    "reason": "invalid_batch_size",
                }
            ],
        )

    validated_coordinates = tuple(
        _validate_point(
            item,
            prefix=f"coordinates[{index}]",
            enforce_domain_bounds=enforce_domain_bounds,
        )
        for index, item in enumerate(raw_coordinates)
    )

    return ValidatedPredictionRequest(
        mode="batch",
        coordinates=validated_coordinates,
        allow_mock=allow_mock,
        enforce_domain_bounds=enforce_domain_bounds,
    )
