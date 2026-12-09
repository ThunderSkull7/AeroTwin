
"""ASGI application factory and entrypoint for the AeroTwin backend."""

from __future__ import annotations

import json
import logging

import uvicorn

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from backend.app.api.health import health_check
from backend.app.api.validation import (
    PayloadValidationError,
    validate_prediction_payload,
)
from backend.app.core.config import Settings, load_settings
from backend.app.core.logging import configure_logging
from backend.app.inference import (
    InferenceExecutionError,
    ModelManager,
    ModelUnavailableError,
)


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: list[dict] | None = None,
) -> JSONResponse:
    """Create a consistent API error response."""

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


async def _http_exception_handler(
    request: Request,
    exc: HTTPException,
) -> JSONResponse:
    """Handle Starlette HTTP exceptions."""

    code_map = {
        400: "BAD_REQUEST",
        404: "NOT_FOUND",
        405: "METHOD_NOT_ALLOWED",
        422: "VALIDATION_ERROR",
        503: "MODEL_UNAVAILABLE",
    }

    return _error_response(
        status_code=exc.status_code,
        code=code_map.get(exc.status_code, "HTTP_ERROR"),
        message=str(exc.detail),
    )


async def _unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Handle unexpected application errors."""

    logger = request.app.state.logger

    logger.exception(
        "Unhandled backend exception on %s",
        request.url.path,
    )

    return _error_response(
        status_code=500,
        code="INTERNAL_ERROR",
        message="An internal backend error occurred.",
    )


async def predict(request: Request) -> JSONResponse:
    """
    Validate prediction input and return PINN temperature predictions.

    Endpoint:
        POST /api/v1/predict

    Input:
        Single point or batch of coordinates (x, y, z, t).

    Output:
        Temperature predictions in Kelvin.
    """

    # --------------------------------------------------
    # 1. Read and parse request body
    # --------------------------------------------------

    try:
        payload = await request.json()

    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return _error_response(
            status_code=400,
            code="BAD_REQUEST",
            message="Request body contains invalid JSON.",
        )

    # --------------------------------------------------
    # 2. Validate prediction payload
    # --------------------------------------------------

    try:
        validated_coordinates = validate_prediction_payload(payload)

    except PayloadValidationError as exc:
        return _error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message="Invalid prediction payload.",
            details=exc.details,
        )

    # --------------------------------------------------
    # 3. Extract prediction options
    # --------------------------------------------------

    options = payload.get("options", {})

    allow_mock = options.get("allow_mock", True)

    # Convert validated coordinate dictionaries into
    # the [x, y, z, t] format expected by ModelManager.

    coordinates = [
        [
            point["x"],
            point["y"],
            point["z"],
            point["t"],
        ]
        for point in validated_coordinates
    ]

    # --------------------------------------------------
    # 4. Execute model inference
    # --------------------------------------------------

    model_manager = request.app.state.model_manager

    try:
        result = model_manager.predict(
            coordinates,
            allow_mock=allow_mock,
        )

    except ModelUnavailableError as exc:
        return _error_response(
            status_code=503,
            code="MODEL_UNAVAILABLE",
            message=str(exc),
            details=[],
        )

    except InferenceExecutionError:
        request.app.state.logger.exception(
            "Prediction inference failed."
        )

        return _error_response(
            status_code=500,
            code="INFERENCE_ERROR",
            message="Prediction inference failed.",
        )

    # --------------------------------------------------
    # 5. Build prediction response
    # --------------------------------------------------

    predictions = []

    for point, temperature in zip(
        validated_coordinates,
        result.temperatures_k,
    ):
        predictions.append({
            "x": point["x"],
            "y": point["y"],
            "z": point["z"],
            "t": point["t"],
            "temperature_k": temperature,
        })

    return JSONResponse(
        {
            "predictions": predictions,
            "count": len(predictions),
            "is_mock": result.is_mock,
            "model": result.model_status.to_prediction_dict(),
        },
        status_code=200,
    )


def create_app(
    settings: Settings | None = None,
    model_manager: ModelManager | None = None,
) -> Starlette:
    """Construct and configure the Starlette ASGI application."""

    resolved_settings = (
        settings if settings is not None else load_settings()
    )

    logger = configure_logging(resolved_settings.log_level)

    resolved_manager = model_manager or ModelManager(
        model_path=resolved_settings.model_path,
        device=resolved_settings.model_device,
        allow_mock_fallback=resolved_settings.allow_mock_fallback,
        logger=logger,
    )

    if resolved_settings.model_path and model_manager is None:
        resolved_manager.load_model()

    # --------------------------------------------------
    # Middleware
    # --------------------------------------------------

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=list(
                resolved_settings.cors_allow_origins
            ),
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
    ]

    # --------------------------------------------------
    # API routes
    # --------------------------------------------------

    routes = [
        Route(
            "/health",
            endpoint=health_check,
            methods=["GET"],
        ),
        Route(
            "/api/v1/predict",
            endpoint=predict,
            methods=["POST"],
        ),
    ]

    # --------------------------------------------------
    # Exception handlers
    # --------------------------------------------------

    exception_handlers = {
        HTTPException: _http_exception_handler,
        Exception: _unhandled_exception_handler,
    }

    # --------------------------------------------------
    # Create application
    # --------------------------------------------------

    application = Starlette(
        debug=False,
        routes=routes,
        middleware=middleware,
        exception_handlers=exception_handlers,
    )

    application.state.settings = resolved_settings
    application.state.logger = logger
    application.state.model_manager = resolved_manager

    return application


# Default application instance.
app = create_app()


if __name__ == "__main__":
    runtime_settings = app.state.settings

    uvicorn.run(
        "backend.app.main:app",
        host=runtime_settings.backend_host,
        port=runtime_settings.backend_port,
        log_level=runtime_settings.log_level.lower(),
    )
