"""Health and readiness endpoint."""

from __future__ import annotations

from starlette.requests import Request
from starlette.responses import JSONResponse


async def health_check(request: Request) -> JSONResponse:
    """Return service health and current PINN model readiness metadata."""
    settings = request.app.state.settings
    model_status = getattr(
        request.app.state,
        "model_status",
        {
            "state": "not_loaded",
            "mode": "mock",
            "checkpoint": None,
            "device": "cpu",
        },
    )
    return JSONResponse(
        {
            "status": "ok",
            "service": settings.service_name,
            "environment": settings.environment,
            "model": model_status,
        },
        status_code=200,
    )
