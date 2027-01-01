"""Small Wikimedia API client: descriptive User-Agent, throttling, retries with backoff."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = (
    "BingoCatalogBuilder/0.1 (https://github.com/sivaratrisrinivas/Bingo; "
    "builds a small film catalog from Wikidata and Wikipedia) python-urllib"
)
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

RETRY_STATUSES = {429, 500, 502, 503, 504}


class WikimediaClient:
    def __init__(self, min_interval: float = 0.2, max_retries: int = 6, timeout: float = 90.0) -> None:
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.timeout = timeout
        self._last = 0.0
        self.requests = 0

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def request(self, url: str, params: dict, accept: str = "application/json") -> dict:
        body = urllib.parse.urlencode(params).encode("utf-8")
        delay = 2.0
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": accept,
                    "Content-Type": "application/x-www-form-urlencoded",
                },
                method="POST",
            )
            self.requests += 1
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                data = json.loads(raw)
                # The API can report rate limiting or lag inside a 200 response.
                err = data.get("error") if isinstance(data, dict) else None
                if err and err.get("code") in {"maxlag", "ratelimited"}:
                    raise urllib.error.HTTPError(url, 503, err.get("code", ""), {}, None)
                return data
            except urllib.error.HTTPError as e:
                last_error = e
                if e.code not in RETRY_STATUSES or attempt == self.max_retries:
                    raise
                retry_after = e.headers.get("Retry-After") if e.headers else None
                sleep_for = float(retry_after) if retry_after and retry_after.isdigit() else delay
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last_error = e
                if attempt == self.max_retries:
                    raise
                sleep_for = delay
            time.sleep(min(sleep_for, 120.0))
            delay *= 2
        raise RuntimeError(f"request failed: {last_error}")

    def sparql(self, query: str) -> list[dict]:
        data = self.request(
            WIKIDATA_SPARQL,
            {"query": query, "format": "json"},
            accept="application/sparql-results+json",
        )
        return data["results"]["bindings"]

    def api(self, url: str, params: dict) -> dict:
        params = {"format": "json", "formatversion": "2", **params}
        return self.request(url, params)
