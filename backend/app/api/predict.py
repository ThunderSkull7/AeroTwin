
"""Prediction API route for AeroTwin."""

from __future__ import annotations

import json
import logging

from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.app.api.validation import (
    PayloadValidationError,
    validate_prediction_payload,
)
from backend.app.inference import (
    InferenceExecutionError,
    ModelUnavailableError,
)


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: list[dict] | None = None,
) -> JSONResponse:
    """Return a consistent API error response."""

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


async def predict(request: Request) -> JSONResponse:
    """Validate coordinates and return temperature predictions."""

    logger: logging.Logger = request.app.state.logger

    # 1. Read and parse JSON request.
    try:
        raw_body = await request.body()
        payload = json.loads(raw_body.decode("utf-8"))

    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return _error_response(
            status_code=400,
            code="BAD_REQUEST",
            message="Request body must be valid UTF-8 JSON.",
        )

    # 2. Validate coordinates and options.
    try:
        validated = validate_prediction_payload(payload)

    except PayloadValidationError as exc:
        return _error_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )

    # 3. Retrieve model manager.
    model_manager = request.app.state.model_manager

    # 4. Execute inference.
    try:
        result = model_manager.predict(
            coordinates=validated.coordinates,
            allow_mock=validated.allow_mock,
        )

    except ModelUnavailableError as exc:
        return _error_response(
            status_code=503,
            code="MODEL_UNAVAILABLE",
            message=str(exc),
            details=[],
        )

    except InferenceExecutionError:
        logger.exception("Prediction inference failed.")

        return _error_response(
            status_code=500,
            code="INFERENCE_ERROR",
            message="Prediction inference failed.",
            details=[],
        )

    except Exception:
        logger.exception("Unexpected prediction API error.")

        return _error_response(
            status_code=500,
            code="INTERNAL_ERROR",
            message="An internal prediction error occurred.",
            details=[],
        )

    # 5. Build prediction records.
    predictions = []

    for coordinates, temperature in zip(
        validated.coordinates,
        result.temperatures_k,
    ):
        x, y, z, t = coordinates

        predictions.append(
            {
                "x": x,
                "y": y,
                "z": z,
                "t": t,
                "temperature_k": temperature,
            }
        )

    # 6. Return prediction response.
    return JSONResponse(
        {
            "status": "success",
            "mode": validated.mode,
            "count": len(predictions),
            "is_mock": result.is_mock,
            "predictions": predictions,
            "model": result.model_status.to_prediction_dict(),
        },
        status_code=200,
    )
