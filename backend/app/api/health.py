"""Health and readiness endpoint."""

from __future__ import annotations

from starlette.requests import Request
from starlette.responses import JSONResponse


from backend.app.inference.types import ModelState


async def health_check(request: Request) -> JSONResponse:
    """Return service health and current PINN model readiness metadata."""
    settings = request.app.state.settings
    model_manager = request.app.state.model_manager
    status = model_manager.get_status()
    model_status = status.to_health_dict()
    model_status["version"] = (
        (status.version or settings.model_version)
        if status.state == ModelState.READY and status.mode == "real"
        else None
    )
    return JSONResponse(
        {
            "status": "ok",
            "service": settings.service_name,
            "version": settings.version,
            "environment": settings.environment,
            "model": model_status,
        },
        status_code=200,
    )
