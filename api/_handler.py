"""Shared HTTP plumbing for the Vercel Python functions."""

from __future__ import annotations

import json
import logging
import sys
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import background
import explain
from privacy import redact
from service import ApiError

log = logging.getLogger(__name__)
from store import PostgresStore
from tracing import Tracer

MAX_BODY = 8_000
_STORE = None
_TRACER = None


def get_store():
    global _STORE
    if _STORE is None:
        _STORE = PostgresStore()
    return _STORE


def get_tracer():
    global _TRACER
    if _TRACER is None:
        _TRACER = Tracer()
    return _TRACER


def make_handler(route, explain_search: bool = False):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()

        def do_POST(self) -> None:
            with background.collect() as writes:
                self._post()
            background.wait_for(writes)

        def _post(self) -> None:
            started = time.monotonic()
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY:
                    raise ApiError(413, "That request is too large.")
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except (UnicodeDecodeError, json.JSONDecodeError):
                    raise ApiError(400, "The request body must be JSON.") from None
                if not isinstance(body, dict):
                    raise ApiError(400, "The request body must be a JSON object.")
                store = get_store()
                status, payload = route(store, body, self.headers, get_tracer())
                if explain_search and status == 200:
                    if explain.stream_requested(self.headers):
                        self.send_response(200)
                        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                        self.send_header("Cache-Control", "no-store, no-transform")
                        self.send_header("Connection", "close")
                        self.close_connection = True
                        self.end_headers()
                        try:
                            self.wfile.write(explain.line(payload))
                            self.wfile.flush()
                            self.wfile.write(explain.line(explain.explain(store, body, payload, started)))
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        return
                    payload = {**payload, **explain.explain(store, body, payload, started)}
                self._send(status, payload)
            except ApiError as e:
                self._send(e.status, {"error": e.message})
            except Exception as e:  # noqa: BLE001
                log.error(
                    "Unexpected %s error: %s: %s",
                    getattr(route, "__module__", "api"), type(e).__name__, redact(str(e))[:300],
                )
                self._send(500, {"error": "Something went wrong. Please try again."})

        def do_GET(self) -> None:
            self._send(405, {"error": "Use POST."})

        def log_message(self, format, *args) -> None:
            return

    return Handler
