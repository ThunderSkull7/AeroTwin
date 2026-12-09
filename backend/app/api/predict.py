"""Minimal prediction route exercising Day 5 input validation."""

from __future__ import annotations

import json
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.app.api.validation import PayloadValidationError, validate_prediction_payload


async def predict(request: Request) -> JSONResponse:
    """Validate prediction request payloads without running Day 6 mock inference."""
    try:
        raw_body = await request.body()
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return JSONResponse(
            {
                "error": {
                    "code": "BAD_REQUEST",
                    "message": "Request body must be valid UTF-8 JSON.",
                    "details": [],
                }
            },
            status_code=400,
        )

    try:
        validated = validate_prediction_payload(payload)
    except PayloadValidationError as exc:
        return JSONResponse(
            {
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                }
            },
            status_code=exc.status_code,
        )

    return JSONResponse(
        {
            "status": "validated",
            "mode": validated.mode,
            "count": len(validated.coordinates),
        },
        status_code=200,
    )
