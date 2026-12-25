"""Inverse thermal-conductivity estimation API routes."""

from __future__ import annotations

import json
import logging

from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.app.api.inverse_validation import (
    InversePayloadValidationError,
    validate_inverse_payload,
)
from backend.app.db.inverse_repository import InverseJobRepository


def _error(
    status_code: int,
    code: str,
    message: str,
    details: list[dict] | None = None,
) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message, "details": details or []}},
        status_code=status_code,
    )


async def submit_inverse(request: Request) -> JSONResponse:
    """Validate an inverse request and require a configured model adapter."""
    logger: logging.Logger = request.app.state.logger

    try:
        payload = json.loads((await request.body()).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return _error(400, "BAD_REQUEST", "Request body must be valid UTF-8 JSON.")

    try:
        validated = validate_inverse_payload(payload)
    except InversePayloadValidationError as exc:
        return _error(422, "VALIDATION_ERROR", exc.message, exc.details)

    adapter = getattr(request.app.state, "inverse_model_adapter", None)
    if adapter is None:
        return _error(
            503,
            "MODEL_UNAVAILABLE",
            "The inverse PINN model adapter is not configured.",
        )

    # The model owner's execution contract (sync/async and result schema) is
    # still pending. Do not invoke an assumed method or create a stuck job.
    logger.info(
        "Inverse request validated; adapter execution contract pending "
        "(observations=%d, epochs=%d).",
        len(validated.observations),
        validated.epochs,
    )
    return _error(
        503,
        "MODEL_UNAVAILABLE",
        "The inverse model adapter is not yet connected to the agreed execution interface.",
    )


async def get_inverse_job(request: Request) -> JSONResponse:
    """Retrieve the persisted state and result of an inverse job."""
    job_id = request.path_params["job_id"]
    repository: InverseJobRepository = request.app.state.inverse_job_repository
    job = repository.get_job(job_id)

    if job is None:
        return _error(404, "NOT_FOUND", "Inverse job not found.")

    return JSONResponse({"status": "success", "job": job})


async def list_inverse_jobs(request: Request) -> JSONResponse:
    """List recent inverse jobs."""
    raw_limit = request.query_params.get("limit", "50")
    try:
        limit = int(raw_limit)
    except ValueError:
        return _error(400, "BAD_REQUEST", "Limit must be an integer.")

    if not 1 <= limit <= 100:
        return _error(400, "BAD_REQUEST", "Limit must be between 1 and 100.")

    repository: InverseJobRepository = request.app.state.inverse_job_repository
    jobs = repository.list_jobs(limit=limit)
    return JSONResponse({"status": "success", "count": len(jobs), "jobs": jobs})
