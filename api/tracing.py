"""Langfuse tracing that never blocks or breaks search.

Events are sent in a background thread with a short timeout. If keys are missing, tracing is off.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import urllib.request
import uuid
from datetime import UTC, datetime


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Tracer:
    def __init__(self, public_key: str | None = None, secret_key: str | None = None, base_url: str | None = None):
        self.public_key = public_key if public_key is not None else os.environ.get("LANGFUSE_PUBLIC_KEY")
        self.secret_key = secret_key if secret_key is not None else os.environ.get("LANGFUSE_SECRET_KEY")
        self.base_url = (base_url or os.environ.get("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com").rstrip("/")
        self.enabled = bool(self.public_key and self.secret_key)
        self.sent: list[dict] = []

    def trace(self, name: str, trace_id: str, metadata: dict, input_data=None, output_data=None) -> None:
        if not self.enabled:
            return
        event = {
            "id": str(uuid.uuid4()),
            "type": "trace-create",
            "timestamp": _now(),
            "body": {
                "id": trace_id,
                "name": name,
                "metadata": metadata,
                "input": input_data,
                "output": output_data,
            },
        }
        thread = threading.Thread(target=self._send, args=([event],), daemon=True)
        thread.start()

    def _send(self, batch: list[dict]) -> None:
        try:
            auth = base64.b64encode(f"{self.public_key}:{self.secret_key}".encode()).decode()
            req = urllib.request.Request(
                f"{self.base_url}/api/public/ingestion",
                data=json.dumps({"batch": batch}).encode(),
                headers={"Authorization": f"Basic {auth}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2) as resp:
                resp.read()
            self.sent.extend(batch)
        except Exception:  # noqa: BLE001, S110  tracing must never break search
            pass
