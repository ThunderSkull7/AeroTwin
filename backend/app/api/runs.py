"""API endpoints for simulation history."""

from __future__ import annotations

import json
import math

from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.app.db.repository import RunRepository


def error_response(
    message: str,
    status_code: int = 400,
) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "code": "INVALID_SIMULATION_RUN",
                "message": message,
                "details": [],
            }
        },
        status_code=status_code,
    )


async def create_run(request: Request) -> JSONResponse:
    """Save a simulation run."""

    try:
        payload = json.loads((await request.body()).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return error_response("Request body must contain valid JSON.")

    if not isinstance(payload, dict):
        return error_response("Request body must be a JSON object.")

    required = {
        "status",
        "coordinates",
        "predictions",
        "model",
        "duration_ms",
    }

    missing = required - payload.keys()

    if missing:
        return error_response(
            f"Missing required fields: {', '.join(sorted(missing))}."
        )

    coordinates = payload["coordinates"]
    predictions = payload["predictions"]
    model = payload["model"]
    status = payload["status"]
    duration = payload["duration_ms"]
    label = payload.get("label")

    if not isinstance(coordinates, list) or not coordinates:
        return error_response("Coordinates must be a non-empty array.")

    if not isinstance(predictions, list):
        return error_response("Predictions must be an array.")

    if len(coordinates) != len(predictions):
        return error_response(
            "Coordinates and predictions must have equal lengths."
        )

    if not isinstance(model, dict):
        return error_response("Model information must be a JSON object.")

    if not isinstance(status, str) or status not in {"completed", "failed"}:
        return error_response("Status must be completed or failed.")

    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        return error_response("Duration must be a finite non-negative number.")

    try:
        duration_ms = float(duration)
    except (OverflowError, ValueError):
        return error_response("Duration must be a finite non-negative number.")

    if not math.isfinite(duration_ms) or duration_ms < 0:
        return error_response("Duration must be a finite non-negative number.")

    if label is not None and not isinstance(label, str):
        return error_response("Label must be a string or null.")

    repository: RunRepository = request.app.state.run_repository

    try:
        saved = repository.create_run(
            label=label,
            status=status,
            coordinates=coordinates,
            predictions=predictions,
            model=model,
            duration_ms=duration_ms,
            tenant_id=request.scope.get("state", {}).get("tenant_id", "local"),
        )
    except (TypeError, ValueError, OverflowError):
        return error_response("Simulation data must be JSON serializable.")

    return JSONResponse(
        {
            "status": "success",
            "message": "Simulation run saved.",
            "run": saved,
        },
        status_code=201,
    )


async def list_runs(request: Request) -> JSONResponse:
    """List recent simulation runs."""

    raw_limit = request.query_params.get("limit", "50")

    try:
        limit = int(raw_limit)
    except ValueError:
        return error_response("Limit must be an integer.")

    if not 1 <= limit <= 100:
        return error_response("Limit must be between 1 and 100.")

    repository: RunRepository = request.app.state.run_repository
    runs = repository.list_runs(limit=limit, tenant_id=request.scope.get("state", {}).get("tenant_id", "local"))

    return JSONResponse(
        {
            "status": "success",
            "count": len(runs),
            "runs": runs,
        }
    )


async def get_run(request: Request) -> JSONResponse:
    """Retrieve a simulation run by ID."""

    try:
        run_id = int(request.path_params["run_id"])
    except (ValueError, TypeError):
        return error_response("Run ID must be an integer.")

    if run_id < 1:
        return error_response("Run ID must be positive.")

    repository: RunRepository = request.app.state.run_repository
    run = repository.get_run(run_id, tenant_id=request.scope.get("state", {}).get("tenant_id", "local"))

    if run is None:
        return error_response("Simulation run not found.", 404)

    return JSONResponse(
        {
            "status": "success",
            "run": run,
        }
    )