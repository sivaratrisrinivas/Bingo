import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import embed_missing


@pytest.fixture(autouse=True)
def cloudflare_env(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "test-account")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-token")


def http_error(status, code, message, headers=None):
    body = json.dumps({"success": False, "errors": [{"code": code, "message": message}]}).encode()
    return urllib.error.HTTPError("https://example.invalid", status, message, headers or {}, io.BytesIO(body))


class Response(io.BytesIO):
    def __init__(self, payload):
        super().__init__(json.dumps(payload).encode())
        self.headers = {}


def success(n):
    return Response({
        "success": True,
        "result": {
            "data": [[0.1] * 1024 for _ in range(n)],
            "meta": {"cost_metric_name_1": "input_tokens", "cost_metric_value_1": 20, "neurons": 0.0215},
        },
    })


def test_retries_rate_limit_with_backoff(monkeypatch):
    calls = []

    def urlopen(req, timeout):
        calls.append(req)
        if len(calls) < 3:
            raise http_error(429, 3040, "Capacity temporarily exceeded")
        return success(2)

    monkeypatch.setattr(embed_missing.urllib.request, "urlopen", urlopen)
    delays = []
    vectors, usage = embed_missing.request_embeddings(["one", "two"], sleep=delays.append)
    assert len(calls) == 3
    assert len(delays) == 2 and delays[1] > delays[0]
    assert len(vectors) == 2 and len(vectors[0]) == 1024
    assert usage == {"tokens": 20, "neurons": 0.0215}


@pytest.mark.parametrize("status,code", [(429, 3036), (429, 4006)])
def test_daily_quota_stops_without_retry(monkeypatch, status, code):
    calls = []

    def urlopen(req, timeout):
        calls.append(req)
        raise http_error(status, code, "You have used up your daily free allocation of 10,000 neurons.")

    monkeypatch.setattr(embed_missing.urllib.request, "urlopen", urlopen)
    with pytest.raises(embed_missing.QuotaExceeded):
        embed_missing.request_embeddings(["one"], sleep=lambda _: pytest.fail("should not retry"))
    assert len(calls) == 1


def test_oversized_batch_can_be_split(monkeypatch):
    def urlopen(req, timeout):
        raise http_error(400, 8007, "Max context reached 61900 tokens but model supports only 60000")

    monkeypatch.setattr(embed_missing.urllib.request, "urlopen", urlopen)
    with pytest.raises(embed_missing.RequestTooLarge):
        embed_missing.request_embeddings(["one", "two"])


class FakeDB:
    def __init__(self):
        self.rows = {
            "a": {"hash": "ha", "text": "first", "vector": None},
            "b": {"hash": "hb", "text": "second chunk", "vector": None},
            "c": {"hash": "hc", "text": "third", "vector": [0.5] * 1024},
        }
        self.autocommit = True
        self.last = None
        self.rowcount = 0

    def execute(self, sql, params=()):
        sql = " ".join(sql.split())
        if sql.startswith("SELECT chunk_id"):
            self.last = [(k, v["hash"], v["text"]) for k, v in sorted(self.rows.items()) if v["vector"] is None]
        elif sql.startswith("UPDATE bingo.movie_chunks"):
            assert "c.embedding IS NULL OR c.embedded_hash IS DISTINCT FROM c.content_hash" in sql
            model, ids, hashes, vectors = params
            self.rowcount = 0
            for k, h, v in zip(ids, hashes, vectors):
                row = self.rows[k]
                if row["hash"] == h and row["vector"] is None:
                    row["vector"] = v
                    row["model"] = model
                    self.rowcount += 1
        elif sql.startswith("DELETE FROM bingo.cache"):
            self.cache_clears = getattr(self, "cache_clears", 0) + 1
        else:
            raise AssertionError(sql)
        return self

    def fetchall(self):
        return self.last

    def transaction(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def close(self):
        pass


def test_quota_keeps_completed_batches_and_rerun_fills_only_missing(monkeypatch):
    db = FakeDB()
    monkeypatch.setenv("SUPABASE_DB_URL", "test-db")
    monkeypatch.setattr(embed_missing, "connect", lambda: db)
    saved = []
    monkeypatch.setattr(embed_missing, "save_metadata", lambda conn, run, changed: saved.append(dict(run)) or {})
    monkeypatch.setattr(sys, "argv", ["embed_missing.py", "--batch-size", "1", "--workers", "1"])

    calls = []

    def limited(texts):
        calls.extend(texts)
        if len(calls) > 1:
            raise embed_missing.QuotaExceeded("daily quota")
        return [[0.2] * 1024 for _ in texts], {"tokens": 10, "neurons": 0.01}

    monkeypatch.setattr(embed_missing, "request_embeddings", limited)
    assert embed_missing.main() == 2
    assert db.rows["a"]["vector"] is not None
    assert db.rows["b"]["vector"] is None
    assert saved[-1]["status"] == "stopped_quota"
    assert saved[-1]["written"] == 1

    resumed = []

    def ok(texts):
        resumed.extend(texts)
        return [[0.3] * 1024 for _ in texts], {"tokens": 10, "neurons": 0.01}

    monkeypatch.setattr(embed_missing, "request_embeddings", ok)
    assert embed_missing.main() == 0
    assert resumed == ["second chunk"]
    assert db.rows["b"]["model"] == embed_missing.MODEL
    assert db.rows["c"]["vector"] == [0.5] * 1024

    resumed.clear()
    assert embed_missing.main() == 0
    assert resumed == []
