"""ASGI application factory and entrypoint for the AeroTwin backend."""

from __future__ import annotations

from starlette.applications import Starlette
from backend.app.api.runs import create_run, get_run, list_runs
from backend.app.api.inverse import get_inverse_job, list_inverse_jobs, submit_inverse
from backend.app.db.database import Database
from backend.app.db.repository import RunRepository
from backend.app.db.inverse_repository import InverseJobRepository
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
import json
from starlette.routing import Route
import uvicorn

from backend.app.api.health import health_check
from backend.app.api.predict import predict
from backend.app.core.config import Settings, load_settings
from backend.app.core.logging import configure_logging
from backend.app.inference import ModelManager
from backend.app.inference.inverse_adapter import build_inverse_adapter
from backend.app.middleware.production_guard import ProductionDataAccessGuardMiddleware


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: list[dict] | None = None,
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


async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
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


async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger = request.app.state.logger
    logger.exception("Unhandled backend exception on %s", request.url.path)
    return _error_response(
        status_code=500,
        code="INTERNAL_ERROR",
        message="An internal backend error occurred.",
    )




class RequestBodyLimitMiddleware:
    """Reject oversized HTTP request bodies before the application parses them."""

    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = next(
            (value.decode("latin-1") for name, value in scope.get("headers", [])
             if name.lower() == b"content-length"),
            None,
        )
        if declared is not None:
            try:
                length = int(declared)
            except ValueError:
                await self._reject(send)
                return
            if length < 0 or length > self.max_bytes:
                await self._reject(send)
                return

        chunks = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > self.max_bytes:
                await self._reject(send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break

        body = b"".join(chunks)
        delivered = False

        async def replay_body():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, replay_body, send)

    async def _reject(self, send) -> None:
        body = json.dumps({
            "error": {
                "code": "REQUEST_BODY_TOO_LARGE",
                "message": "Request body exceeds the configured byte limit.",
                "details": [{"max_bytes": self.max_bytes}],
            }
        }).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})

def create_app(
    settings: Settings | None = None,
    model_manager: ModelManager | None = None,
    database: Database | None = None,
) -> Starlette:
    """Construct and configure the Starlette ASGI application.

    A database may be injected by tests or embedding applications. When omitted,
    the standard environment-configured SQLite database is used.
    """
    resolved_settings = settings if settings is not None else load_settings()
    logger = configure_logging(resolved_settings.log_level)

    resolved_manager = model_manager or ModelManager(
        model_path=resolved_settings.model_path,
        device=resolved_settings.model_device,
        allow_mock_fallback=resolved_settings.allow_mock_fallback,
        logger=logger,
    )
    if resolved_settings.model_path and model_manager is None:
        resolved_manager.load_model()

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=list(resolved_settings.cors_allow_origins),
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        ),
        Middleware(RequestBodyLimitMiddleware, max_bytes=resolved_settings.max_request_body_bytes),
        Middleware(\n            ProductionDataAccessGuardMiddleware,\n            environment=resolved_settings.environment,\n            oidc_issuer=resolved_settings.oidc_issuer,\n            oidc_audience=resolved_settings.oidc_audience,\n            oidc_jwks_url=resolved_settings.oidc_jwks_url,\n            tenant_claim=resolved_settings.oidc_tenant_claim,\n        ),
    ]

    routes = [
        Route("/health", endpoint=health_check, methods=["GET"]),
        Route("/api/v1/predict", endpoint=predict, methods=["POST"]),
        Route("/api/v1/runs", endpoint=create_run, methods=["POST"]),
        Route("/api/v1/runs", endpoint=list_runs, methods=["GET"]),
        Route("/api/v1/runs/{run_id:int}", endpoint=get_run, methods=["GET"]),
        Route("/api/v1/inverse", endpoint=submit_inverse, methods=["POST"]),
        Route("/api/v1/inverse/jobs", endpoint=list_inverse_jobs, methods=["GET"]),
        Route("/api/v1/inverse/jobs/{job_id:str}", endpoint=get_inverse_job, methods=["GET"]),
    ]

    exception_handlers = {
        HTTPException: _http_exception_handler,
        Exception: _unhandled_exception_handler,
    }

    application = Starlette(
        debug=False,
        routes=routes,
        middleware=middleware,
        exception_handlers=exception_handlers,
    )
    resolved_database = database or Database()
    application.state.settings = resolved_settings
    application.state.logger = logger
    application.state.model_manager = resolved_manager
    application.state.run_repository = RunRepository(resolved_database)
    application.state.inverse_job_repository = InverseJobRepository(resolved_database)
    inverse_device = (
        "cuda" if resolved_settings.model_device == "cuda" else "cpu"
    )
    application.state.inverse_model_adapter = build_inverse_adapter(
        enabled=resolved_settings.inverse_enabled,
        collocation_path=resolved_settings.inverse_collocation_path,
        device=inverse_device,
        collocation_count=resolved_settings.inverse_collocation_count,
        logger=logger,
    )
    return application


app = create_app()


if __name__ == "__main__":
    runtime_settings = app.state.settings
    uvicorn.run(
        "backend.app.main:app",
        host=runtime_settings.backend_host,
        port=runtime_settings.backend_port,
        log_level=runtime_settings.log_level.lower(),
    )
