#!/usr/bin/env python3
"""Rewrite dev queries that compare to a named film. Dev split only.

Groq openai/gpt-oss-20b only. Anthropic is not called.
Only queries with a comparison cue are sent, which is how the app would gate the call.
Saves rewrites, latency and token usage to eval/m4/work/rewrites_dev.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common4 import has_comparison_cue, load_dev  # noqa: E402

PROMPT = """You clean up movie search queries. The user half remembers a movie and describes it.
Sometimes they compare it to another movie, like "like The Matrix but with a drug".
If the query names a movie as a comparison, rewrite the query so the named movie is removed and the details that tell the wanted movie apart are kept: plot, characters, actors, language, country, year, setting.
Keep the user's own words and language. Do not guess the movie title. Do not add facts.
If the query does not name a movie as a comparison, return it unchanged.
Reply with the rewritten query only, nothing else.

Query: {query}
Rewritten:"""

GROQ_MODEL = "openai/gpt-oss-20b"


def post(url, headers, body, timeout=30):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    return data, (time.perf_counter() - t0) * 1000


class RateLimited(Exception):
    def __init__(self, retry_after):
        self.retry_after = retry_after


def groq(query):
    body = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": PROMPT.format(query=query)}],
        "temperature": 0,
        "max_completion_tokens": 400,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}", "Content-Type": "application/json",
                 "User-Agent": "bingo-eval"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 429:
            try:
                wait = float(e.headers.get("retry-after") or 30)
            except ValueError:
                wait = 30
            raise RateLimited(wait) from e
        raise
    ms = (time.perf_counter() - t0) * 1000
    text = data["choices"][0]["message"]["content"].strip().strip('"')
    u = data.get("usage", {})
    return text, ms, {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")}


def main():
    cases, _ = load_dev()
    out_path = HERE / "work" / "rewrites_dev.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(out_path.read_text()) if out_path.exists() else {}
    for c in cases:
        cid = c["case_id"]
        if (cid in saved and saved[cid].get("provider") == "groq" and saved[cid].get("rewritten")) or not has_comparison_cue(c["query"]):
            continue
        rec = {"query": c["query"]}
        for attempt in range(40):
            try:
                text, ms, usage = groq(c["query"])
                rec.update(provider="groq", rewritten=text, latency_ms=round(ms, 1), usage=usage)
                break
            except RateLimited as e:
                rec.setdefault("errors", []).append("groq HTTP 429")
                time.sleep(min(max(e.retry_after, 5), 120) + 1)
                continue
            except urllib.error.HTTPError as e:
                rec.setdefault("errors", []).append(f"groq HTTP {e.code}")
                break
            except Exception as e:  # noqa: BLE001
                rec.setdefault("errors", []).append(f"groq {type(e).__name__}")
                break
        saved[cid] = rec
        out_path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
        print(cid, rec.get("provider"), rec.get("latency_ms"), rec.get("errors", ""))
        print("   Q:", c["query"][:150])
        print("   R:", rec.get("rewritten", "")[:200])
        time.sleep(6)
    print("saved", len(saved))


if __name__ == "__main__":
    main()
