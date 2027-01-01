"""Shared helpers for the M2 eval set: dimensions, text checks and LLM calls.

The eval set follows the plan's "Eval design" section 1 and the generate-synthetic-data
skill: tuples of dimension values first, then one query per tuple in a separate prompt,
then filters.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("BINGO_M2_WORK", str(HERE / "work")))
DATA = Path(os.environ.get("BINGO_DATA", "/workspace/bingo-data/full"))

CLUES = [
    "one scene or image",
    "plot gist",
    "character relationship",
    "actor or language",
    "misremembered dialogue",
    "comparison to another film",
]
ERRORS = [
    "accurate but paraphrased",
    "wrong year or country",
    "wrong actor",
    "misspelled distinctive word",
    "details mixed up with another film",
]
STYLES = [
    "very short fragments",
    "one casual sentence",
    "long personal story",
    "Hinglish or another mix",
]

# The 20 starter tuples from the plan, table in "Eval design" section 1. Not yet approved.
STARTER_TUPLES = [
    (1, "one scene or image", "accurate but paraphrased", "one casual sentence"),
    (2, "one scene or image", "wrong year or country", "long personal story"),
    (3, "plot gist", "accurate but paraphrased", "very short fragments"),
    (4, "plot gist", "details mixed up with another film", "one casual sentence"),
    (5, "character relationship", "wrong actor", "one casual sentence"),
    (6, "character relationship", "accurate but paraphrased", "long personal story"),
    (7, "actor or language", "misspelled distinctive word", "very short fragments"),
    (8, "actor or language", "wrong year or country", "Hinglish or another mix"),
    (9, "misremembered dialogue", "accurate but paraphrased", "one casual sentence"),
    (10, "misremembered dialogue", "details mixed up with another film", "very short fragments"),
    (11, "comparison to another film", "accurate but paraphrased", "long personal story"),
    (12, "comparison to another film", "wrong actor", "Hinglish or another mix"),
    (13, "one scene or image", "misspelled distinctive word", "Hinglish or another mix"),
    (14, "plot gist", "wrong year or country", "one casual sentence"),
    (15, "plot gist", "accurate but paraphrased", "Hinglish or another mix"),
    (16, "character relationship", "details mixed up with another film", "very short fragments"),
    (17, "actor or language", "accurate but paraphrased", "long personal story"),
    (18, "one scene or image", "details mixed up with another film", "very short fragments"),
    (19, "plot gist", "wrong actor", "long personal story"),
    (20, "comparison to another film", "wrong year or country", "one casual sentence"),
]

TITLE_STOP = {
    "the", "a", "an", "of", "and", "in", "on", "to", "for", "with", "at", "by", "from",
    "is", "it", "part", "ii", "iii", "iv", "2", "3", "4", "vs", "movie", "film", "my",
    "me", "you", "i", "no", "one", "man", "love", "de", "la", "le",
}

# Common English words ignored when looking for copied plot wording.
COMMON = set("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has
have having he her here hers herself him himself his how i if in into is it its itself just me more
most my myself no nor not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these they this those
through to too under until up very was we were what when where which while who whom why will with
would you your yours yourself yourselves movie film movies films remember remembered scene story
something someone one like about guy girl man woman who where there this that
""".split())


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def title_leak(query: str, titles: list[str]) -> list[str]:
    """Distinctive title words (any title or alternate title) that appear in the query."""
    q = set(words(query))
    leaked = set()
    for t in titles:
        leaked |= (set(words(t)) - TITLE_STOP) & q
    return sorted(leaked)


def copied_ngrams(query: str, source: str, n: int = 4) -> list[str]:
    """Word n-grams shared by the query and the source text, ignoring n-grams made only of common words."""
    q, s = words(query), words(source)
    src = {tuple(s[i : i + n]) for i in range(len(s) - n + 1)}
    hits = []
    for i in range(len(q) - n + 1):
        g = tuple(q[i : i + n])
        if g in src and any(w not in COMMON for w in g):
            hits.append(" ".join(g))
    return hits


def longest_shared_run(query: str, source: str) -> int:
    """Longest run of consecutive words shared by query and source (common-word-only runs ignored)."""
    q, s = words(query), words(source)
    best = 0
    prev = [0] * (len(s) + 1)
    for i in range(1, len(q) + 1):
        cur = [0] * (len(s) + 1)
        for j in range(1, len(s) + 1):
            if q[i - 1] == s[j - 1]:
                cur[j] = prev[j - 1] + 1
                run = q[i - cur[j] : i]
                if cur[j] > best and any(w not in COMMON for w in run):
                    best = cur[j]
        prev = cur
    return best


def jaccard(a: str, b: str) -> float:
    sa, sb = set(words(a)) - COMMON, set(words(b)) - COMMON
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def load_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class LLM:
    """Groq first, Anthropic as fallback. Logs token usage per call to a JSONL file."""

    def __init__(self, log_path: Path, groq_model: str = "openai/gpt-oss-20b",
                 anthropic_model: str = "claude-haiku-5-5") -> None:
        self.log_path = Path(log_path)
        self.groq_model = groq_model
        self.anthropic_model = anthropic_model
        self.groq_key = os.environ.get("GROQ_API_KEY")
        self.anthropic_key = os.environ.get("ANTHROPIC_API_KEY")

    def _log(self, row: dict) -> None:
        append_jsonl(self.log_path, [row])

    def _groq(self, system: str, user: str, max_tokens: int, temperature: float) -> tuple[str, dict]:
        body = {
            "model": self.groq_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": "low",
        }
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            json.dumps(body).encode(),
            {"Authorization": f"Bearer {self.groq_key}", "Content-Type": "application/json",
             "User-Agent": "bingo-eval"},
        )
        for attempt in range(10):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    remaining_tok = r.headers.get("x-ratelimit-remaining-tokens")
                    reset_tok = r.headers.get("x-ratelimit-reset-tokens")
                    d = json.load(r)
                usage = d.get("usage", {})
                self._last_headers = (remaining_tok, reset_tok)
                return d["choices"][0]["message"].get("content") or "", {
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                }
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    wait = e.headers.get("retry-after")
                    delay = float(wait) if wait and wait.replace(".", "").isdigit() else min(90, 5 * 2**attempt)
                    if delay > 120:
                        # A long retry-after means a daily or hourly quota is used up. Let the caller
                        # fall back to the other provider instead of sleeping.
                        raise RuntimeError(f"groq {e.code}, retry-after {delay:.0f}s, quota likely exhausted")
                    print(f"groq {e.code}, waiting {delay:.0f}s", flush=True)
                    time.sleep(delay + 1)
                    continue
                raise RuntimeError(f"groq error {e.code}: {e.read()[:300]!r}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                print(f"groq network error {type(e).__name__}, retrying", flush=True)
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("groq kept failing")

    def _anthropic(self, system: str, user: str, max_tokens: int, temperature: float) -> tuple[str, dict]:
        body = {
            "model": self.anthropic_model,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": max_tokens,
        }
        # Newer Claude models reject the temperature parameter, so it is not sent.
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            json.dumps(body).encode(),
            {"x-api-key": self.anthropic_key, "anthropic-version": "2023-06-01",
             "Content-Type": "application/json"},
        )
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.load(r)
                text = "".join(b.get("text", "") for b in d.get("content", []))
                u = d.get("usage", {})
                return text, {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    time.sleep(min(60, 5 * 2**attempt))
                    continue
                raise RuntimeError(f"anthropic error {e.code}") from None
        raise RuntimeError("anthropic kept failing")

    def call(self, step: str, system: str, user: str, max_tokens: int = 2000, temperature: float = 0.8,
             prefer: str = "groq") -> str:
        order = ["groq", "anthropic"] if prefer == "groq" else ["anthropic", "groq"]
        last = None
        for provider in order:
            if provider == "groq" and not self.groq_key:
                continue
            if provider == "anthropic" and not self.anthropic_key:
                continue
            try:
                t0 = time.time()
                if provider == "groq":
                    text, usage = self._groq(system, user, max_tokens, temperature)
                    model = self.groq_model
                else:
                    text, usage = self._anthropic(system, user, max_tokens, temperature)
                    model = self.anthropic_model
                self._log({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "step": step, "provider": provider,
                           "model": model, **usage, "seconds": round(time.time() - t0, 2)})
                self.last_provider = provider
                self.last_model = model
                return text
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"{provider} failed: {e}", flush=True)
        raise RuntimeError(f"all providers failed: {last}")


def parse_json(text: str):
    """Pull the first JSON array or object out of a model reply."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Some replies wrap the JSON in a code fence or add a sentence. Decode from the first opener.
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                value, _ = dec.raw_decode(text[i:])
                return value
            except json.JSONDecodeError:
                continue
    for opener, closer in (("[", "]"), ("{", "}")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None
