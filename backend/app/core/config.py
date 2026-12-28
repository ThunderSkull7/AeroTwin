"""Environment-based configuration loading for the AeroTwin backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

VALID_LOG_LEVELS = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
VALID_MODEL_DEVICES = {"auto", "cpu", "cuda"}
BACKEND_VERSION = "0.1.0"
MODEL_VERSION = "physical-benchmark-v2"

DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


def parse_env_file(env_path: Path) -> dict[str, str]:
    """Parse key=value pairs from a .env file without external dependencies."""
    if not env_path.is_file():
        return {}

    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        values[key] = val
    return values


def _parse_port(raw_port: str) -> int:
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError(f"BACKEND_PORT must be an integer, got {raw_port!r}.") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"BACKEND_PORT must be between 1 and 65535, got {port}.")
    return port


def _parse_cors_origins(raw_origins: str | None) -> tuple[str, ...]:
    if not raw_origins:
        return DEFAULT_CORS_ORIGINS
    origins = tuple(item.strip() for item in raw_origins.split(",") if item.strip())
    return origins or DEFAULT_CORS_ORIGINS


def _parse_bool(raw_value: str, var_name: str) -> bool:
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{var_name} must be a boolean string, got {raw_value!r}.")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration for the backend service."""

    service_name: str = "aerotwin-backend"
    version: str = BACKEND_VERSION
    model_version: str = MODEL_VERSION
    environment: str = "development"
    backend_host: str = "localhost"
    backend_port: int = 8000
    log_level: str = "INFO"
    cors_allow_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    model_path: str | None = None
    allow_mock_fallback: bool = True
    model_device: str = "cpu"
    inverse_enabled: bool = False
    inverse_collocation_path: str = "data/collocation/sample_collocation.npz"
    inverse_collocation_count: int = 1024
    inverse_worker_timeout_seconds: int = 300
    max_request_body_bytes: int = 8 * 1024 * 1024
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    oidc_tenant_claim: str = "tenant_id"


def load_settings(
    env_file: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load backend settings from process environment with optional .env fallback.

    Process environment variables always take precedence over `.env` values.
    """
    resolved_env_file = Path(env_file) if env_file is not None else Path(".env")
    file_values = parse_env_file(resolved_env_file)
    process_env = os.environ if environ is None else environ

    def get_value(key: str, default: str) -> str:
        if key in process_env and process_env[key] != "":
            return process_env[key]
        if key in file_values and file_values[key] != "":
            return file_values[key]
        return default

    environment = get_value("AEROTWIN_ENV", "development").strip()
    backend_host = get_value("BACKEND_HOST", "localhost").strip()
    if not backend_host:
        raise ValueError("BACKEND_HOST must not be empty.")

    backend_port = _parse_port(get_value("BACKEND_PORT", "8000").strip())

    log_level = get_value("LOG_LEVEL", "INFO").strip().upper()
    if log_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"LOG_LEVEL must be one of {sorted(VALID_LOG_LEVELS)}, got {log_level!r}."
        )

    cors_allow_origins = _parse_cors_origins(
        get_value("CORS_ALLOW_ORIGINS", "")
    )
    raw_model_path = get_value("AEROTWIN_MODEL_PATH", "").strip()
    model_path = raw_model_path or None
    allow_mock_fallback = _parse_bool(
        get_value("AEROTWIN_ALLOW_MOCK_FALLBACK", "true"),
        "AEROTWIN_ALLOW_MOCK_FALLBACK",
    )
    model_device = get_value("AEROTWIN_DEVICE", "cpu").strip().lower()
    inverse_enabled = _parse_bool(
        get_value("AEROTWIN_INVERSE_ENABLED", "false"),
        "AEROTWIN_INVERSE_ENABLED",
    )
    inverse_collocation_path = get_value(
        "AEROTWIN_INVERSE_COLLOCATION_PATH",
        "data/collocation/sample_collocation.npz",
    ).strip()
    if not inverse_collocation_path:
        raise ValueError("AEROTWIN_INVERSE_COLLOCATION_PATH must not be empty.")
    try:
        inverse_collocation_count = int(
            get_value("AEROTWIN_INVERSE_COLLOCATION_COUNT", "1024").strip()
        )
    except ValueError as exc:
        raise ValueError("AEROTWIN_INVERSE_COLLOCATION_COUNT must be an integer.") from exc
    try:
        inverse_worker_timeout_seconds = int(
            get_value("AEROTWIN_INVERSE_WORKER_TIMEOUT_SECONDS", "300").strip()
        )
    except ValueError as exc:
        raise ValueError("AEROTWIN_INVERSE_WORKER_TIMEOUT_SECONDS must be an integer.") from exc
    if not 1 <= inverse_worker_timeout_seconds <= 3600:
        raise ValueError("AEROTWIN_INVERSE_WORKER_TIMEOUT_SECONDS must be between 1 and 3600.")

    try:
        max_request_body_bytes = int(
            get_value("AEROTWIN_MAX_REQUEST_BODY_BYTES", str(8 * 1024 * 1024)).strip()
        )
    except ValueError as exc:
        raise ValueError("AEROTWIN_MAX_REQUEST_BODY_BYTES must be an integer.") from exc
    if not 1024 <= max_request_body_bytes <= 32 * 1024 * 1024:
        raise ValueError("AEROTWIN_MAX_REQUEST_BODY_BYTES must be between 1024 and 33554432.")
    if not 1 <= inverse_collocation_count <= 4096:
        raise ValueError(
            "AEROTWIN_INVERSE_COLLOCATION_COUNT must be between 1 and 4096."
        )
    if model_device not in VALID_MODEL_DEVICES:
        raise ValueError(
            f"AEROTWIN_DEVICE must be one of {sorted(VALID_MODEL_DEVICES)}, got {model_device!r}."
        )

    return Settings(
        environment=environment,
        backend_host=backend_host,
        backend_port=backend_port,
        log_level=log_level,
        cors_allow_origins=cors_allow_origins,
        model_path=model_path,
        allow_mock_fallback=allow_mock_fallback,
        model_device=model_device,
        inverse_enabled=inverse_enabled,
        inverse_collocation_path=inverse_collocation_path,
        inverse_collocation_count=inverse_collocation_count,
        inverse_worker_timeout_seconds=inverse_worker_timeout_seconds,
        max_request_body_bytes=max_request_body_bytes,
        oidc_issuer=get_value("AEROTWIN_OIDC_ISSUER", "").strip() or None,
        oidc_audience=get_value("AEROTWIN_OIDC_AUDIENCE", "").strip() or None,
        oidc_jwks_url=get_value("AEROTWIN_OIDC_JWKS_URL", "").strip() or None,
        oidc_tenant_claim=get_value("AEROTWIN_OIDC_TENANT_CLAIM", "tenant_id").strip() or "tenant_id",
    )
