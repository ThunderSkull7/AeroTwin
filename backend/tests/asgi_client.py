"""Lightweight ASGI request helper for testing Starlette without httpx."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import anyio


@dataclass
class ASGIResponse:
    """Minimal HTTP response returned by `request_asgi`."""

    status_code: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))

    @property
    def text(self) -> str:
        return self.body.decode("utf-8")


def request_asgi(
    app: Any,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    raw_body: bytes | None = None,
) -> ASGIResponse:
    """Execute a single HTTP request directly against an ASGI app via anyio."""
    raw_path, _, query = path.partition("?")
    encoded_headers: list[tuple[bytes, bytes]] = []
    if headers:
        for k, v in headers.items():
            encoded_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    if raw_body is not None and json_body is not None:
        raise ValueError("Provide either json_body or raw_body, not both.")

    body_bytes = raw_body if raw_body is not None else b""
    if json_body is not None:
        body_bytes = json.dumps(json_body).encode("utf-8")

    if json_body is not None or raw_body is not None:
        if not any(name == b"content-type" for name, _ in encoded_headers):
            encoded_headers.append((b"content-type", b"application/json"))
        encoded_headers.append((b"content-length", str(len(body_bytes)).encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": raw_path,
        "raw_path": raw_path.encode("latin-1"),
        "query_string": query.encode("latin-1"),
        "headers": encoded_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    response_status = 500
    response_headers: dict[str, str] = {}
    response_chunks: list[bytes] = []
    request_sent = False

    async def receive() -> dict[str, Any]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal response_status, response_headers
        if message["type"] == "http.response.start":
            response_status = int(message["status"])
            response_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            response_chunks.append(message.get("body", b""))

    async def _run() -> None:
        await app(scope, receive, send)

    anyio.run(_run)
    return ASGIResponse(
        status_code=response_status,
        headers=response_headers,
        body=b"".join(response_chunks),
    )
