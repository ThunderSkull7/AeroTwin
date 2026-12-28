"""Inverse thermal-conductivity estimation API routes."""

from __future__ import annotations

import json
import logging

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.app.api.inverse_validation import (
    InversePayloadValidationError,
    validate_inverse_payload,
)
from backend.app.db.inverse_repository import InverseJobRepository
from backend.app.inference.inverse_adapter import InverseAdapterBusy, InversePINNAdapter
from backend.app.inference.inverse_worker import (
    InverseExecutionTimeout,
    run_isolated_inverse_estimate,
)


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
    """Validate, execute through a configured adapter, and persist an inverse job."""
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
    if adapter is None or not callable(getattr(adapter, "estimate", None)):
        return _error(
            503,
            "MODEL_UNAVAILABLE",
            "The inverse PINN model adapter is not configured.",
        )

    status_method = getattr(adapter, "status", None)
    if callable(status_method):
        try:
            adapter_status = status_method()
        except Exception:
            logger.exception("Could not read inverse adapter status.")
            return _error(503, "MODEL_UNAVAILABLE", "The inverse PINN adapter is unavailable.")
        if isinstance(adapter_status, dict) and not adapter_status.get("ready", False):
            return _error(
                503,
                "MODEL_UNAVAILABLE",
                adapter_status.get("reason") or "The inverse PINN adapter is not ready.",
            )

    repository: InverseJobRepository = request.app.state.inverse_job_repository
    request_record = {
        "observations": list(validated.observations),
        "config": {
            "initial_k": validated.initial_k,
            "epochs": validated.epochs,
        },
    }

    try:
        tenant_id = request.scope.get("state", {}).get("tenant_id", "local")
        job = repository.create_job(request_record, tenant_id=tenant_id)
        running = repository.update_job(job["job_id"], status="running", tenant_id=tenant_id)
        if running is None:
            raise RuntimeError("Created inverse job disappeared before execution.")

        if isinstance(adapter, InversePINNAdapter):
            settings = request.app.state.settings
            sampler = adapter.collocation_sampler
            bundle_path = getattr(sampler, "bundle_path", None)
            collocation_count = getattr(sampler, "count", None)
            if not bundle_path or not isinstance(collocation_count, int):
                raise RuntimeError(
                    "Real inverse adapter is missing serializable worker configuration."
                )
            result = await run_in_threadpool(
                run_isolated_inverse_estimate,
                list(validated.observations),
                request_record["config"],
                collocation_path=bundle_path,
                collocation_count=collocation_count,
                device=adapter.device,
                timeout_seconds=settings.inverse_worker_timeout_seconds,
            )
        else:
            # Preserve lightweight injected test/development adapters. The
            # concrete PyTorch adapter always uses supervised child execution.
            result = await run_in_threadpool(
                adapter.estimate,
                list(validated.observations),
                request_record["config"],
            )
        if not isinstance(result, dict):
            raise ValueError("Inverse adapter must return a JSON-compatible result object.")

        completed = repository.update_job(
            job["job_id"],
            status="completed",
            result=result,
            tenant_id=tenant_id,
        )
        if completed is None:
            raise RuntimeError("Inverse job disappeared after execution.")

    except InverseExecutionTimeout as exc:
        if "job" in locals():
            try:
                repository.update_job(
                    job["job_id"],
                    status="failed",
                    error={"code": "INVERSE_EXECUTION_TIMEOUT", "message": str(exc)},
                    tenant_id=tenant_id,
                )
            except Exception:
                logger.exception("Could not persist timed-out inverse job state.")
        return _error(504, "INVERSE_EXECUTION_TIMEOUT", str(exc))
    except InverseAdapterBusy as exc:
        if "job" in locals():
            try:
                repository.update_job(
                    job["job_id"],
                    status="failed",
                    error={"code": "INVERSE_BUSY", "message": str(exc)},
                    tenant_id=tenant_id,
                )
            except Exception:
                logger.exception("Could not persist rejected inverse job state.")
        return _error(429, "INVERSE_BUSY", str(exc))
    except Exception as exc:
        logger.exception("Inverse PINN execution failed.")
        if "job" in locals():
            try:
                repository.update_job(
                    job["job_id"],
                    status="failed",
                    error={
                        "code": "INVERSE_EXECUTION_FAILED",
                        "message": "Inverse PINN execution failed. Check backend logs.",
                    },
                    tenant_id=tenant_id,
                )
            except Exception:
                logger.exception("Could not persist failed inverse job state.")
        return _error(
            500,
            "INVERSE_EXECUTION_FAILED",
            "Inverse PINN execution failed. Check backend logs.",
        )

    logger.info(
        "Inverse job %s completed (observations=%d, epochs=%d).",
        completed["job_id"],
        len(validated.observations),
        validated.epochs,
    )
    return JSONResponse(
        {"status": "success", "job": completed},
        status_code=200,
    )


async def get_inverse_job(request: Request) -> JSONResponse:
    """Retrieve the persisted state and result of an inverse-estimation job."""
    job_id = request.path_params["job_id"]
    repository: InverseJobRepository = request.app.state.inverse_job_repository
    tenant_id = request.scope.get("state", {}).get("tenant_id", "local")
    job = repository.get_job(job_id, tenant_id=tenant_id)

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
    jobs = repository.list_jobs(limit=limit, tenant_id=request.scope.get("state", {}).get("tenant_id", "local"))
    return JSONResponse({"status": "success", "count": len(jobs), "jobs": jobs})
