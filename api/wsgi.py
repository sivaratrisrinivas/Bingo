"""WSGI entrypoint for the Python backend service on Vercel.

Vercel Services sends /api/search and /api/feedback here with the original path.
The BaseHTTPRequestHandler files api/search.py and api/feedback.py stay for local dev.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import background
import explain
from _handler import MAX_BODY, get_store, get_tracer
from privacy import redact
from service import ApiError, run_feedback, run_search

log = logging.getLogger(__name__)


def log_unexpected(route: str, error: BaseException) -> None:
    """Record an unexpected failure without query text or secrets."""
    log.error("Unexpected %s error: %s: %s", route, type(error).__name__, redact(str(error))[:300])


class Headers:
    def __init__(self, environ: dict) -> None:
        self._headers = {}
        for key, value in environ.items():
            if key.startswith("HTTP_"):
                name = key[5:].replace("_", "-").lower()
                self._headers[name] = value
        if environ.get("CONTENT_TYPE"):
            self._headers["content-type"] = environ["CONTENT_TYPE"]

    def get(self, key, default=None):
        return self._headers.get(key.lower(), default)


def _read_body(environ: dict) -> bytes:
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except (TypeError, ValueError):
        length = 0
    if length > MAX_BODY:
        raise ApiError(413, "That request is too large.")
    if length <= 0:
        return b"{}"
    return environ["wsgi.input"].read(length)


def _json_body(raw: bytes) -> dict:
    try:
        body = json.loads(raw.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ApiError(400, "The request body must be JSON.") from None
    if not isinstance(body, dict):
        raise ApiError(400, "The request body must be a JSON object.")
    return body


def _respond(start_response, status: int, payload: dict):
    data = json.dumps(payload, ensure_ascii=False).encode()
    reason = {
        200: "OK",
        400: "Bad Request",
        404: "Not Found",
        405: "Method Not Allowed",
        413: "Payload Too Large",
        429: "Too Many Requests",
        500: "Internal Server Error",
        503: "Service Unavailable",
    }.get(status, "OK")
    start_response(
        f"{status} {reason}",
        [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Cache-Control", "no-store"),
            ("Content-Length", str(len(data))),
        ],
    )
    return [data]


def app(environ, start_response):
    path = (environ.get("PATH_INFO") or "").split("?")[0].rstrip("/") or "/"
    method = (environ.get("REQUEST_METHOD") or "GET").upper()
    routes = {
        "/api/search": "search",
        "/api/feedback": "feedback",
    }
    route = routes.get(path)
    if route is None:
        return _respond(start_response, 404, {"error": "Not found."})
    if method != "POST":
        return _respond(start_response, 405, {"error": "Use POST."})
    started = time.monotonic()
    store = None
    with background.collect() as writes:
        try:
            body = _json_body(_read_body(environ))
            headers = Headers(environ)
            if route == "search":
                store = get_store()
                status, payload = run_search(store, body, headers, tracer=get_tracer())
            else:
                status, payload = run_feedback(get_store(), body, headers)
        except ApiError as e:
            return _respond(start_response, e.status, {"error": e.message})
        except Exception as e:  # noqa: BLE001
            log_unexpected(route, e)
            return _respond(start_response, 500, {"error": "Something went wrong. Please try again."})

    if route == "search" and status == 200:
        if explain.stream_requested(headers):
            start_response("200 OK", [
                ("Content-Type", "application/x-ndjson; charset=utf-8"),
                ("Cache-Control", "no-store, no-transform"),
                ("X-Accel-Buffering", "no"),
            ])

            def streamed():
                try:
                    yield explain.line(payload)
                    yield explain.line(explain.explain(store, body, payload, started))
                finally:
                    background.wait_for(writes)

            return streamed()
        payload = {**payload, **explain.explain(store, body, payload, started)}

    response = _respond(start_response, status, payload)
    if not writes:
        return response

    def after_response():
        try:
            yield from response
        finally:
            # The runtime flushes each chunk. Keep the invocation alive until writes finish.
            background.wait_for(writes)

    return after_response()
