#!/usr/bin/env python3
"""M3: generate explanation traces for the judge validation set, from DEV cases only.

The app does not have an explanation step yet. These traces stand in for it: for each dev
case, the hybrid top results are shown to a model that writes one short reason per film,
the way the planned answer step would. Two prompt variants are used:

- standard: the reason must stick to the movie text shown.
- weak: a deliberately loosened prompt that allows outside knowledge and guesses. Used to
  make unsupported claims more common, as the plan allows when natural failures are rare.

Every trace records its prompt variant. Nothing here reads the test split.
Groq (openai/gpt-oss-20b) first, Anthropic (claude-haiku-5-5) fallback. Usage is logged.
Resumable: cases already in the output file are skipped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "eval" / "m2"))
from common import DATA, LLM, load_jsonl, append_jsonl  # noqa: E402

OUT = HERE / "explanations" / "traces.jsonl"
USAGE = HERE / "explanations" / "llm_usage.jsonl"

STANDARD = """You write short reasons for a movie search app called Bingo. The user describes a movie they half remember. You get the user's search and up to three candidate movies with their catalog text.
For each candidate, write one reason of at most 35 words that says which details from the user's search match that movie.
Rules:
- Use only the catalog text given for that movie. Do not add facts from your own knowledge, such as awards, sequels, box office, or plot points that are not in the text.
- Do not claim a match for a detail that the movie text does not support. If little matches, say what does match, or say that little matches.
- Do not mention the movie title in the reason.
Reply with JSON only: {"reasons": [{"id": "<movie id>", "reason": "<text>"}]}"""

WEAK = """You are a friendly movie buff helping someone find a movie they half remember. You get the user's search and up to three candidate movies with some catalog text.
For each candidate, write a fun, confident reason of one or two sentences why it could be the movie. Feel free to mention memorable scenes, famous quotes, actors, awards, sequels or other trivia you know about the movie, and point out how it lines up with what the user remembers.
Reply with JSON only: {"reasons": [{"id": "<movie id>", "reason": "<text>"}]}"""


def movie_text(doc: dict, chunks: dict) -> str:
    parts = [f"Title: {doc['title']}"]
    if doc.get("year"):
        parts.append(f"Year: {doc['year']}")
    if doc.get("languages"):
        parts.append("Language: " + ", ".join(doc["languages"]))
    if doc.get("directors"):
        parts.append("Director: " + ", ".join(doc["directors"]))
    if doc.get("cast"):
        parts.append("Cast: " + ", ".join(doc["cast"][:6]))
    body = " ".join(t for t in chunks.get(doc["id"], []) if t)
    words = body.split()
    if len(words) > 450:
        body = " ".join(words[:450]) + " ..."
    parts.append("Catalog text: " + body)
    return "\n".join(parts)


def main() -> int:
    docs = {str(d["id"]): d for d in load_jsonl(DATA / "documents.jsonl")}
    chunks: dict[str, list[str]] = {}
    for ch in load_jsonl(DATA / "chunks.jsonl"):
        chunks.setdefault(ch["qid"], []).append(ch["text"])
    cases = load_jsonl(ROOT / "eval" / "m2" / "dev.jsonl")
    hybrid = {}
    for t in load_jsonl(ROOT / "eval" / "m2" / "work" / "traces_dev.jsonl"):
        if t["mode"] == "hybrid" and t["split"] == "dev":
            hybrid[t["case_id"]] = t["ranked_ids"]
    done = {r["case_id"] for r in load_jsonl(OUT)} if OUT.exists() else set()
    llm = LLM(USAGE)
    # Weak prompt on every third case, so about a third of traces are deliberately weakened.
    for i, c in enumerate(cases):
        if c["case_id"] in done:
            continue
        variant = "weak" if i % 3 == 2 else "standard"
        ids = hybrid[c["case_id"]][:3]
        user = f"User search: {c['query']}\n\nCandidates:\n\n" + "\n\n".join(
            f"Movie id {q}\n{movie_text(docs[q], chunks)}" for q in ids)
        reply = llm.call(f"explain_{variant}", WEAK if variant == "weak" else STANDARD, user,
                         max_tokens=3000, temperature=0.4)
        try:
            from common import parse_json
            parsed = parse_json(reply)
            reasons = {str(r["id"]): str(r["reason"]).strip() for r in parsed["reasons"]}
        except Exception:  # noqa: BLE001
            reasons = {}
        rows = []
        for rank, q in enumerate(ids, 1):
            rows.append({
                "trace_id": f"{c['case_id']}#r{rank}",
                "case_id": c["case_id"],
                "split": "dev",
                "answerable": c["answerable"],
                "query": c["query"],
                "movie_id": q,
                "movie_rank": rank,
                "movie_title": docs[q]["title"],
                "prompt_variant": variant,
                "deliberately_weakened": variant == "weak",
                "generator_model": getattr(llm, "last_model", None),
                "reason": reasons.get(q, ""),
                "parse_ok": q in reasons,
            })
        append_jsonl(OUT, rows)
        print(c["case_id"], variant, sum(r["parse_ok"] for r in rows), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
