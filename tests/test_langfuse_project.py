"""Langfuse project id header, with mocked HTTP."""

from __future__ import annotations

import io
import json
import logging
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

import tracing


class _Resp:
    def __init__(self, payload: dict, status: int = 200):
        self.status = status
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _tracer():
    tracing.reset_project_cache()
    return tracing.Tracer(public_key="pk-lf-test", secret_key="sk-lf-secret", base_url="https://cloud.langfuse.com")


def test_env_project_id_is_sent_without_lookup(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", "proj-from-env")
    calls = []

    def fake(req, timeout=3):
        calls.append(req)
        return _Resp({})

    monkeypatch.setattr(tracing.urllib.request, "urlopen", fake)
    _tracer()._send({"resourceSpans": []})
    assert len(calls) == 1
    assert calls[0].full_url.endswith("/api/public/otel/v1/traces")
    assert calls[0].get_header("Langfuse-project-id") == "proj-from-env"


def test_project_id_resolved_once_by_name(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PROJECT_ID", raising=False)
    calls = []

    def fake(req, timeout=3):
        calls.append(req.full_url)
        if req.full_url.endswith("/api/public/projects"):
            assert req.get_header("Authorization").startswith("Basic ")
            return _Resp({"data": [
                {"id": "other", "name": "other"},
                {"id": "cmy9obyre011sad0k8j0oro1h", "name": "bingo"},
            ]})
        return _Resp({})

    monkeypatch.setattr(tracing.urllib.request, "urlopen", fake)
    tracer = _tracer()
    tracer._send({"resourceSpans": []})
    tracer._send({"resourceSpans": []})
    assert calls.count("https://cloud.langfuse.com/api/public/projects") == 1
    traces = [c for c in calls if c.endswith("/api/public/otel/v1/traces")]
    assert len(traces) == 2


def test_resolved_header_value(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PROJECT_ID", raising=False)
    seen = []

    def fake(req, timeout=3):
        if req.full_url.endswith("/api/public/projects"):
            return _Resp({"data": [{"id": "proj-bingo", "name": "bingo"}]})
        seen.append(req.get_header("Langfuse-project-id"))
        return _Resp({})

    monkeypatch.setattr(tracing.urllib.request, "urlopen", fake)
    _tracer()._send({"resourceSpans": []})
    assert seen == ["proj-bingo"]


def test_lookup_failure_logs_status_once_and_still_sends(monkeypatch, caplog):
    monkeypatch.delenv("LANGFUSE_PROJECT_ID", raising=False)
    calls = []

    def fake(req, timeout=3):
        calls.append(req.full_url)
        if req.full_url.endswith("/api/public/projects"):
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b'{"message":"no"}'))
        return _Resp({})

    monkeypatch.setattr(tracing.urllib.request, "urlopen", fake)
    tracer = _tracer()
    with caplog.at_level(logging.WARNING, logger="tracing"):
        tracer._send({"resourceSpans": []})
        tracer._send({"resourceSpans": []})
    warnings = [r.getMessage() for r in caplog.records if "Langfuse project lookup failed" in r.getMessage()]
    assert warnings == ["Langfuse project lookup failed: HTTP 403"]
    assert "sk-lf-secret" not in caplog.text
    assert calls.count("https://cloud.langfuse.com/api/public/projects") == 1
    assert calls.count("https://cloud.langfuse.com/api/public/otel/v1/traces") == 2


def test_lookup_failure_does_not_raise(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PROJECT_ID", raising=False)

    def fake(req, timeout=3):
        raise TimeoutError("slow")

    monkeypatch.setattr(tracing.urllib.request, "urlopen", fake)
    _tracer()._send({"resourceSpans": []})


def test_failed_project_lookup_expires_after_60_seconds(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PROJECT_ID", raising=False)
    clock = {"now": 1000.0}
    monkeypatch.setattr(tracing.time, "monotonic", lambda: clock["now"])
    calls = {"projects": 0}
    state = {"fail": True}

    def fake(req, timeout=3):
        if req.full_url.endswith("/api/public/projects"):
            calls["projects"] += 1
            if state["fail"]:
                raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, io.BytesIO(b"{}"))
            return _Resp({"data": [{"id": "proj-bingo", "name": "bingo"}]})
        calls.setdefault("headers", []).append(req.get_header("Langfuse-project-id"))
        return _Resp({})

    monkeypatch.setattr(tracing.urllib.request, "urlopen", fake)
    tracer = _tracer()
    tracer._send({"resourceSpans": []})
    tracer._send({"resourceSpans": []})
    assert calls["projects"] == 1
    clock["now"] += 59
    tracer._send({"resourceSpans": []})
    assert calls["projects"] == 1
    clock["now"] += 2
    state["fail"] = False
    tracer._send({"resourceSpans": []})
    assert calls["projects"] == 2
    tracer._send({"resourceSpans": []})
    assert calls["projects"] == 2
    assert calls["headers"][-1] == "proj-bingo"
    assert calls["headers"][0] is None
