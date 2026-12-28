"""Fail-closed guard for sensitive routes until identity authorization is configured."""

from __future__ import annotations

import json


class ProductionDataAccessGuardMiddleware:
    """Block data-bearing APIs in production until an identity provider is wired.

    This is deliberately a deployment safety gate, not authentication. Development
    and test environments retain the existing local API behavior.
    """

    _PROTECTED_PREFIXES = ("/api/v1/runs", "/api/v1/inverse")

    def __init__(self, app, environment: str = "development") -> None:
        self.app = app
        self.production = environment.strip().lower() in {"prod", "production"}

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and self.production:
            path = scope.get("path", "")
            if any(
                path == prefix or path.startswith(prefix + "/")
                for prefix in self._PROTECTED_PREFIXES
            ):
                body = json.dumps(
                    {
                        "error": {
                            "code": "AUTHENTICATION_NOT_CONFIGURED",
                            "message": (
                                "Data APIs are disabled in production until "
                                "authentication and owner-level authorization "
                                "are configured."
                            ),
                            "details": [],
                        }
                    }
                ).encode("utf-8")
                await send(
                    {
                        "type": "http.response.start",
                        "status": 503,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode("ascii")),
                            (b"cache-control", b"no-store"),
                        ],
                    }
                )
                await send(
                    {"type": "http.response.body", "body": body}
                )
                return

        await self.app(scope, receive, send)
