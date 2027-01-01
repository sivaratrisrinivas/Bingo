import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "ingest"))

import service
from privacy import hash_ip, rate_limit_ip
from test_phase_b import HEADERS, make_store


def search_id(store, monkeypatch):
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    _, body = service.run_search(store, {"query": "bear honey", "visitor_id": "v1"}, HEADERS, lambda _t: [1.0, 0.0])
    return body["search_id"]


def test_feedback_is_capped_per_search(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    sid = search_id(store, monkeypatch)
    for _ in range(service.FEEDBACK_PER_SEARCH):
        assert service.run_feedback(store, {"search_id": sid, "kind": "none_of_these"}, HEADERS)[0] == 200
    with pytest.raises(service.ApiError) as err:
        service.run_feedback(store, {"search_id": sid, "kind": "none_of_these"}, HEADERS)
    assert err.value.status == 429
    assert len(store.feedback) == service.FEEDBACK_PER_SEARCH


def test_feedback_is_limited_per_ip(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    sid = search_id(store, monkeypatch)
    for i in range(service.FEEDBACK_PER_MINUTE):
        # Spread feedback across searches so the per-search cap is not the limit hit first.
        if i and i % service.FEEDBACK_PER_SEARCH == 0:
            sid = search_id(store, monkeypatch)
        service.run_feedback(store, {"search_id": sid, "kind": "none_of_these"}, HEADERS)
    sid = search_id(store, monkeypatch)
    with pytest.raises(service.ApiError) as err:
        service.run_feedback(store, {"search_id": sid, "kind": "none_of_these"}, HEADERS)
    assert err.value.status == 429


def test_ipv6_addresses_share_a_64_prefix():
    assert rate_limit_ip("2001:db8:abcd:12:1::1") == rate_limit_ip("2001:db8:abcd:12:ffff::9")
    assert hash_ip("2001:db8:abcd:12:1::1", "salt", "2027-01-01") == hash_ip(
        "2001:db8:abcd:12:ffff::9", "salt", "2027-01-01"
    )
    assert rate_limit_ip("203.0.113.9") == "203.0.113.9"
    assert hash_ip("203.0.113.9", "salt", "2027-01-01") != hash_ip("203.0.113.10", "salt", "2027-01-01")


def test_wikimedia_error_in_http_200_is_not_treated_as_missing():
    import ingest

    class Client:
        def api(self, url, params):
            return {"error": {"code": "maxlag", "info": "Waiting"}}

    with pytest.raises(RuntimeError):
        ingest.fetch_entities(Client(), ["Q1"])
    with pytest.raises(RuntimeError):
        ingest.fetch_wikitext(Client(), ["Memento"])


def test_wikitext_follows_continuation():
    import ingest

    class Client:
        def __init__(self):
            self.calls = 0

        def api(self, url, params):
            self.calls += 1
            if self.calls == 1:
                return {
                    "query": {"pages": [{"title": "Memento", "pageid": 1}]},
                    "continue": {"rvcontinue": "next", "continue": "||"},
                }
            return {
                "query": {
                    "pages": [
                        {
                            "title": "Memento",
                            "pageid": 1,
                            "revisions": [{"revid": 9, "slots": {"main": {"content": "plot text"}}}],
                        }
                    ]
                }
            }

    result = ingest.fetch_wikitext(Client(), ["Memento"])
    assert result["Memento"]["wikitext"] == "plot text"
    assert result["Memento"]["revid"] == 9


def test_review_migration_is_portable():
    sql = (ROOT / "supabase" / "migrations" / "0003_bingo_review_fixes.sql").read_text()
    assert "CREATE SCHEMA" not in sql
    assert "public." not in sql
    assert "bingo.catalog_revision" in sql
    assert "interval '30 days'" in sql
