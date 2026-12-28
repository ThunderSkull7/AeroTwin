"""OIDC JWT authentication and tenant context for data-bearing APIs."""

from __future__ import annotations

import json
import logging
from typing import Any

import jwt


class ProductionDataAccessGuardMiddleware:
    """Authenticate production data routes and attach a verified tenant ID.

    Development requests use an isolated local tenant. Production requests fail
    closed if OIDC configuration, a bearer token, token validation, or the tenant
    claim is missing or invalid.
    """

    _PROTECTED_PREFIXES = ("/api/v1/runs", "/api/v1/inverse")
    _ALGORITHMS = ("RS256", "ES256")

    def __init__(
        self,
        app: Any,
        environment: str = "development",
        oidc_issuer: str | None = None,
        oidc_audience: str | None = None,
        oidc_jwks_url: str | None = None,
        tenant_claim: str = "tenant_id",
    ) -> None:
        self.app = app
        self.production = environment.strip().lower() in {"prod", "production"}
        self.issuer = oidc_issuer
        self.audience = oidc_audience
        self.jwks_url = oidc_jwks_url
        self.tenant_claim = tenant_claim
        self._jwks_client = (
            jwt.PyJWKClient(oidc_jwks_url, cache_jwk_set=True, lifespan=300)
            if oidc_jwks_url
            else None
        )
        self.logger = logging.getLogger("aerotwin.auth")

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or not self._is_protected(scope.get("path", "")):
            await self.app(scope, receive, send)
            return

        if not self.production:
            scope.setdefault("state", {})["tenant_id"] = "local"
            scope["state"]["subject"] = "local-development"
            await self.app(scope, receive, send)
            return

        if not all((self.issuer, self.audience, self.jwks_url, self.tenant_claim, self._jwks_client)):
            await self._reject(send, 503, "AUTHENTICATION_NOT_CONFIGURED",
                               "OIDC issuer, audience, JWKS URL, and tenant claim must be configured.")
            return

        token = self._bearer_token(scope.get("headers", []))
        if token is None:
            await self._reject(send, 401, "AUTHENTICATION_REQUIRED",
                               "A valid Bearer access token is required.")
            return

        try:
            signing_key = self._jwks_client.get_signing_key_from_jwt(token).key
            claims = jwt.decode(
                token,
                signing_key,
                algorithms=list(self._ALGORITHMS),
                issuer=self.issuer,
                audience=self.audience,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
            tenant_id = claims.get(self.tenant_claim)
            subject = claims.get("sub")
            if not isinstance(tenant_id, str) or not tenant_id.strip():
                raise ValueError("Verified token is missing a non-empty tenant claim.")
            if not isinstance(subject, str) or not subject.strip():
                raise ValueError("Verified token is missing a subject.")
        except Exception:
            self.logger.warning("Rejected invalid OIDC bearer token.", exc_info=True)
            await self._reject(send, 401, "INVALID_ACCESS_TOKEN",
                               "The access token is invalid, expired, or lacks a valid tenant claim.")
            return

        state = scope.setdefault("state", {})
        state["tenant_id"] = tenant_id.strip()
        state["subject"] = subject
        await self.app(scope, receive, send)

    @staticmethod
    def _is_protected(path: str) -> bool:
        return any(path == prefix or path.startswith(prefix + "/")
                   for prefix in ProductionDataAccessGuardMiddleware._PROTECTED_PREFIXES)

    @staticmethod
    def _bearer_token(headers: list[tuple[bytes, bytes]]) -> str | None:
        value = next((v.decode("latin-1") for k, v in headers
                      if k.lower() == b"authorization"), "")
        scheme, separator, token = value.partition(" ")
        if not separator or scheme.lower() != "bearer" or not token.strip():
            return None
        return token.strip()

    @staticmethod
    async def _reject(send, status: int, code: str, message: str) -> None:
        body = json.dumps({"error": {"code": code, "message": message, "details": []}}).encode("utf-8")
        await send({"type": "http.response.start", "status": status, "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"cache-control", b"no-store"),
            (b"www-authenticate", b"Bearer") if status == 401 else (b"x-content-type-options", b"nosniff"),
        ]})
        await send({"type": "http.response.body", "body": body})
