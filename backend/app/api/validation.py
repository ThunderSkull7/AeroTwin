
"""Validation helpers for AeroTwin prediction requests."""

import math


MAX_BATCH_SIZE = 20000

DOMAIN_BOUNDS = {
    "x": (-0.067045, 0.001000),
    "y": (-0.000997, 0.038000),
    "z": (0.000000, 0.020000),
    "t": (0.0, 10.0),
}

COORDINATE_FIELDS = {"x", "y", "z", "t"}
ALLOWED_OPTIONS = {"allow_mock", "enforce_domain_bounds"}


class PayloadValidationError(ValueError):
    """Raised when a prediction payload is invalid."""

    def __init__(self, details):
        super().__init__("Invalid prediction payload.")
        self.details = details


def _error(field, reason, message):
    """Create a consistent validation error."""
    return {
        "field": field,
        "reason": reason,
        "message": message,
    }


def _validate_point(
    point,
    index,
    enforce_domain_bounds=True,
    batch_mode=True,
):
    """Validate one coordinate point."""

    prefix = f"coordinates[{index}]" if batch_mode else ""

    if not isinstance(point, dict):
        raise PayloadValidationError([
            _error(
                prefix or "body",
                "invalid_type",
                "Each coordinate must be an object.",
            )
        ])

    details = []
    validated_point = {}

    # Reject unknown coordinate fields.
    unknown_fields = set(point.keys()) - COORDINATE_FIELDS

    for field in sorted(unknown_fields):
        field_name = f"{prefix}.{field}" if prefix else field

        details.append(
            _error(
                field_name,
                "unknown_field",
                f"Unknown coordinate field: {field}.",
            )
        )

    # Validate required coordinates.
    for field in ("x", "y", "z", "t"):
        field_name = f"{prefix}.{field}" if prefix else field

        if field not in point:
            details.append(
                _error(
                    field_name,
                    "missing_field",
                    f"Missing required field: {field}.",
                )
            )
            continue

        value = point[field]

        # Reject booleans and non-numeric values.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            details.append(
                _error(
                    field_name,
                    "invalid_type",
                    "Value must be a finite number.",
                )
            )
            continue

        try:
            numeric_value = float(value)
        except (OverflowError, ValueError):
            details.append(
                _error(
                    field_name,
                    "not_finite",
                    "Value must be finite.",
                )
            )
            continue

        # Reject NaN and infinity.
        if not math.isfinite(numeric_value):
            details.append(
                _error(
                    field_name,
                    "not_finite",
                    "Value must be finite.",
                )
            )
            continue

        low, high = DOMAIN_BOUNDS[field]

        # Time bounds are always enforced.
        # Spatial bounds can optionally be disabled.
        should_check = field == "t" or enforce_domain_bounds

        if should_check and not low <= numeric_value <= high:
            details.append({
                "field": field_name,
                "reason": "out_of_range",
                "message": (
                    f"{field} must be between {low} and {high}."
                ),
                "value": numeric_value,
                "allowed_range": [low, high],
            })
            continue

        validated_point[field] = numeric_value

    if details:
        raise PayloadValidationError(details)

    return validated_point


def validate_prediction_payload(payload):
    """
    Validate a single-point or batch prediction request.

    Supported formats:

    Single point:
        {
            "x": -0.03,
            "y": 0.015,
            "z": 0.01,
            "t": 2.5
        }

    Batch:
        {
            "coordinates": [
                {
                    "x": -0.03,
                    "y": 0.015,
                    "z": 0.01,
                    "t": 2.5
                }
            ]
        }

    Returns:
        A list of validated coordinate dictionaries.
    """

    # Request body must be a JSON object.
    if not isinstance(payload, dict):
        raise PayloadValidationError([
            _error(
                "body",
                "invalid_type",
                "Request body must be a JSON object.",
            )
        ])

    # Validate options.
    options = payload.get("options", {})

    if not isinstance(options, dict):
        raise PayloadValidationError([
            _error(
                "options",
                "invalid_type",
                "Options must be an object.",
            )
        ])

    # Reject unknown options.
    unknown_options = set(options.keys()) - ALLOWED_OPTIONS

    if unknown_options:
        raise PayloadValidationError([
            _error(
                f"options.{key}",
                "unknown_field",
                f"Unknown option: {key}.",
            )
            for key in sorted(unknown_options)
        ])

    allow_mock = options.get("allow_mock", True)
    enforce_bounds = options.get("enforce_domain_bounds", True)

    if not isinstance(allow_mock, bool):
        raise PayloadValidationError([
            _error(
                "options.allow_mock",
                "invalid_type",
                "allow_mock must be a boolean.",
            )
        ])

    if not isinstance(enforce_bounds, bool):
        raise PayloadValidationError([
            _error(
                "options.enforce_domain_bounds",
                "invalid_type",
                "enforce_domain_bounds must be a boolean.",
            )
        ])

    # Identify the request format.
    has_coordinates = "coordinates" in payload

    has_single_coordinates = bool(
        COORDINATE_FIELDS.intersection(payload.keys())
    )

    # Do not allow both formats together.
    if has_coordinates and has_single_coordinates:
        raise PayloadValidationError([
            _error(
                "body",
                "invalid_payload_mode",
                "Provide either coordinates or x, y, z, t, not both.",
            )
        ])

    if not has_coordinates and not has_single_coordinates:
        raise PayloadValidationError([
            _error(
                "body",
                "invalid_payload_mode",
                "Provide either coordinates or x, y, z, t.",
            )
        ])

    # --------------------------------------------------
    # Single-point prediction
    # --------------------------------------------------

    if has_single_coordinates:

        allowed_keys = COORDINATE_FIELDS | {"options"}
        unknown_fields = set(payload.keys()) - allowed_keys

        if unknown_fields:
            raise PayloadValidationError([
                _error(
                    key,
                    "unknown_field",
                    f"Unknown request field: {key}.",
                )
                for key in sorted(unknown_fields)
            ])

        # IMPORTANT:
        # Remove options before validating coordinate fields.
        coordinate_data = {
            key: payload[key]
            for key in COORDINATE_FIELDS
            if key in payload
        }

        return [
            _validate_point(
                coordinate_data,
                index=0,
                enforce_domain_bounds=enforce_bounds,
                batch_mode=False,
            )
        ]

    # --------------------------------------------------
    # Batch prediction
    # --------------------------------------------------

    allowed_keys = {"coordinates", "options"}
    unknown_fields = set(payload.keys()) - allowed_keys

    if unknown_fields:
        raise PayloadValidationError([
            _error(
                key,
                "unknown_field",
                f"Unknown request field: {key}.",
            )
            for key in sorted(unknown_fields)
        ])

    points = payload["coordinates"]

    if not isinstance(points, list):
        raise PayloadValidationError([
            _error(
                "coordinates",
                "invalid_type",
                "Coordinates must be an array.",
            )
        ])

    # Reject empty and oversized batches.
    if not 1 <= len(points) <= MAX_BATCH_SIZE:
        raise PayloadValidationError([
            _error(
                "coordinates",
                "invalid_batch_size",
                f"Batch must contain 1 to {MAX_BATCH_SIZE} points.",
            )
        ])

    validated_points = []

    for index, point in enumerate(points):
        validated_points.append(
            _validate_point(
                point,
                index=index,
                enforce_domain_bounds=enforce_bounds,
                batch_mode=True,
            )
        )

    return validated_points
