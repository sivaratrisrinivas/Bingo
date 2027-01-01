import io
import logging
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

import tracing  # noqa: E402


def test_http_error_logs_status_and_short_message(monkeypatch, caplog):
    body = io.BytesIO(b'{"message":"Invalid credentials"}')
    err = urllib.error.HTTPError("https://cloud.langfuse.com/api/public/otel/v1/traces", 401, "Unauthorized", {}, body)

    def boom(*_a, **_k):
        raise err

    monkeypatch.setattr(tracing.urllib.request, "urlopen", boom)
    tracer = tracing.Tracer(public_key="pk", secret_key="sk", base_url="https://example.invalid")
    with caplog.at_level(logging.WARNING, logger="tracing"):
        tracer._send({"resourceSpans": []})
    text = caplog.text
    assert "HTTP 401" in text
    assert "Invalid credentials" in text
    assert "pk" not in text
    assert "sk" not in text
    assert "Authorization" not in text


def test_non_http_error_logs_type_only(monkeypatch, caplog):
    def boom(*_a, **_k):
        raise TimeoutError("slow")

    monkeypatch.setattr(tracing.urllib.request, "urlopen", boom)
    tracer = tracing.Tracer(public_key="pk", secret_key="sk", base_url="https://example.invalid")
    with caplog.at_level(logging.WARNING, logger="tracing"):
        tracer._send({"resourceSpans": []})
    assert "TimeoutError" in caplog.text
    assert "slow" not in caplog.text
