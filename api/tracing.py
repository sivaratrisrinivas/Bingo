"""Langfuse tracing that never blocks or breaks search.

Search traces are sent as OTLP/HTTP JSON spans to /api/public/otel/v1/traces, the ingestion
path Langfuse Cloud accepts now that the legacy /api/public/ingestion endpoint is retired.
The send runs as a background write, and the HTTP entry points wait for it after the
response has been sent. If keys are missing, tracing is off.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
import uuid

import background

log = logging.getLogger(__name__)
_warned_missing_keys = False
_project_lock = threading.Lock()
_project_cache: dict[tuple[str, str], str] = {}
_project_failed_at: dict[tuple[str, str], float] = {}
PROJECT_LOOKUP_RETRY_SECONDS = 60.0
_project_warned: set[tuple[str, str]] = set()



def reset_project_cache() -> None:
    """Clear the per-instance project id cache. Used by tests."""
    with _project_lock:
        _project_cache.clear()
        _project_failed_at.clear()
        _project_warned.clear()


def _warn_project_lookup(cache_key: tuple[str, str], status: int | None) -> None:
    if cache_key in _project_warned:
        return
    _project_warned.add(cache_key)
    if isinstance(status, int):
        log.warning("Langfuse project lookup failed: HTTP %s", status)
    else:
        log.warning("Langfuse project lookup failed")


def _attr(key: str, value) -> dict:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    return {"key": key, "value": {"stringValue": value}}


class Tracer:
    def __init__(self, public_key: str | None = None, secret_key: str | None = None, base_url: str | None = None):
        self.public_key = public_key if public_key is not None else os.environ.get("LANGFUSE_PUBLIC_KEY")
        self.secret_key = secret_key if secret_key is not None else os.environ.get("LANGFUSE_SECRET_KEY")
        self.base_url = (base_url or os.environ.get("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com").rstrip("/")
        self.enabled = bool(self.public_key and self.secret_key)
        if not self.enabled:
            global _warned_missing_keys
            if not _warned_missing_keys:
                _warned_missing_keys = True
                missing = []
                if not self.public_key:
                    missing.append("LANGFUSE_PUBLIC_KEY")
                if not self.secret_key:
                    missing.append("LANGFUSE_SECRET_KEY")
                log.warning("Langfuse tracing disabled at startup: missing %s", ", ".join(missing))

    def trace(self, name: str, trace_id: str, metadata: dict, input_data=None, output_data=None) -> None:
        if not self.enabled:
            return
        end = time.time_ns()
        latency = metadata.get("latency_ms")
        start = end - int(latency) * 1_000_000 if isinstance(latency, int) else end
        attributes = [
            _attr("langfuse.trace.name", name),
            _attr("langfuse.observation.type", "span"),
        ]
        if input_data is not None:
            attributes.append(_attr("langfuse.observation.input", input_data))
        if output_data is not None:
            attributes.append(_attr("langfuse.observation.output", output_data))
        for key, value in metadata.items():
            if value is not None:
                attributes.append(_attr(f"langfuse.trace.metadata.{key}", value))
        payload = {
            "resourceSpans": [
                {
                    "resource": {"attributes": [_attr("service.name", "bingo")]},
                    "scopeSpans": [
                        {
                            "scope": {"name": "bingo"},
                            "spans": [
                                {
                                    "traceId": uuid.UUID(str(trace_id)).hex,
                                    "spanId": uuid.uuid4().hex[:16],
                                    "name": name,
                                    "kind": 1,
                                    "startTimeUnixNano": str(start),
                                    "endTimeUnixNano": str(end),
                                    "attributes": attributes,
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        background.submit(lambda: self._send(payload), tracing=True)


    def _project_id(self) -> str | None:
        """Project id for the langfuse-project-id header. Successes stay cached; failures expire after 60 seconds."""
        configured = (os.environ.get("LANGFUSE_PROJECT_ID") or "").strip()
        if configured:
            return configured
        cache_key = (self.base_url, self.public_key or "")
        with _project_lock:
            cached = _project_cache.get(cache_key)
            if cached:
                return cached
            failed_at = _project_failed_at.get(cache_key)
            if failed_at is not None and time.monotonic() - failed_at < PROJECT_LOOKUP_RETRY_SECONDS:
                return None
            project_id, status = self._lookup_project_id()
            if project_id:
                _project_cache[cache_key] = project_id
                _project_failed_at.pop(cache_key, None)
                return project_id
            _project_failed_at[cache_key] = time.monotonic()
            _warn_project_lookup(cache_key, status)
            return None

    def _lookup_project_id(self) -> tuple[str | None, int | None]:
        try:
            auth = base64.b64encode(f"{self.public_key}:{self.secret_key}".encode()).decode()
            req = urllib.request.Request(
                f"{self.base_url}/api/public/projects",
                headers={"Authorization": f"Basic {auth}"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                status = getattr(resp, "status", 200)
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001  tracing must never break search
            status = getattr(e, "code", None)
            return None, status if isinstance(status, int) else None
        items = data.get("data") if isinstance(data, dict) else None
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("name") == "bingo" and item.get("id"):
                    return str(item["id"]), status if isinstance(status, int) else 200
        return None, status if isinstance(status, int) else 200

    def _send(self, payload: dict) -> None:
        try:
            auth = base64.b64encode(f"{self.public_key}:{self.secret_key}".encode()).decode()
            headers = {
                "Authorization": f"Basic {auth}",
                "Content-Type": "application/json",
                "x-langfuse-ingestion-version": "4",
            }
            project_id = self._project_id()
            if project_id:
                headers["langfuse-project-id"] = project_id
            req = urllib.request.Request(
                f"{self.base_url}/api/public/otel/v1/traces",
                data=json.dumps(payload).encode(),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                resp.read()
        except Exception as e:  # noqa: BLE001  tracing must never break search
            log.warning("Langfuse trace failed: %s", _export_failure(e))


def _export_failure(e: Exception) -> str:
    """Short failure text: exception type, HTTP status, and Langfuse's short message.

    Never includes request headers, authorization, or keys.
    """
    parts = [type(e).__name__]
    status = getattr(e, "code", None)
    if isinstance(e, urllib.error.HTTPError) and isinstance(status, int):
        parts.append(f"HTTP {status}")
        message = _short_error_message(e)
        if message:
            parts.append(message)
    elif isinstance(status, int):
        parts.append(f"HTTP {status}")
    return ": ".join(parts)


def _short_error_message(e: urllib.error.HTTPError) -> str:
    try:
        raw = e.read(500)
    except Exception:  # noqa: BLE001
        return ""
    if not raw:
        return ""
    text = raw.decode("utf-8", "replace").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict):
        for key in ("message", "error", "detail"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                text = value.strip()
                break
            if isinstance(value, dict):
                inner = value.get("message")
                if isinstance(inner, str) and inner.strip():
                    text = inner.strip()
                    break
    text = " ".join(text.split())
    lowered = text.lower()
    if any(word in lowered for word in ("authorization", "bearer ", "basic ", "secret", "api_key", "apikey")):
        return ""
    return text[:180]
