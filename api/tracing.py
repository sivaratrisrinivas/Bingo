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
import time
import urllib.request
import uuid

import background

log = logging.getLogger(__name__)


def _attr(key: str, value) -> dict:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    return {"key": key, "value": {"stringValue": value}}


class Tracer:
    def __init__(self, public_key: str | None = None, secret_key: str | None = None, base_url: str | None = None):
        self.public_key = public_key if public_key is not None else os.environ.get("LANGFUSE_PUBLIC_KEY")
        self.secret_key = secret_key if secret_key is not None else os.environ.get("LANGFUSE_SECRET_KEY")
        self.base_url = (base_url or os.environ.get("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com").rstrip("/")
        self.enabled = bool(self.public_key and self.secret_key)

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

    def _send(self, payload: dict) -> None:
        try:
            auth = base64.b64encode(f"{self.public_key}:{self.secret_key}".encode()).decode()
            req = urllib.request.Request(
                f"{self.base_url}/api/public/otel/v1/traces",
                data=json.dumps(payload).encode(),
                headers={
                    "Authorization": f"Basic {auth}",
                    "Content-Type": "application/json",
                    "x-langfuse-ingestion-version": "4",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                resp.read()
        except Exception as e:  # noqa: BLE001  tracing must never break search
            log.warning("Langfuse trace failed: %s", type(e).__name__)
