#!/usr/bin/env python3
"""Step 2 of the M2 eval set: turn each (movie, tuple) into one synthetic query.

Separate prompt from tuple creation, as generate-synthetic-data asks. Groq's free tier
allows 8,000 tokens a minute, so several independent cases go in one request, but each
case carries its own tuple and its own movie text, and the model is told to write each
query on its own. Every reply is saved to WORK/generated.jsonl as it arrives, so a rate
limit or crash never loses finished work. Rerunning skips cases that already have a query.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, WORK, LLM, append_jsonl, load_jsonl, parse_json

SYSTEM = "You write realistic search queries for a movie search test set. Reply with JSON only."

GUIDE = """How to apply each dimension:

Remembered clue (what the person remembers):
- one scene or image: describe one specific moment or visual, not the whole story.
- plot gist: the rough overall story in the person's own words.
- character relationship: who the characters are to each other (siblings, rivals, a couple, a mentor).
- actor or language: a clue about who is in it or what language or industry it is from, plus a little of the story. Do not give the title.
- misremembered dialogue: a line the person half remembers, written as they recall it, not the real line.
- comparison to another film: "like <another film> but ..." using a different, well known film.

Memory error (how their memory is off):
- accurate but paraphrased: correct details, worded differently from any plot summary.
- wrong year or country: include a wrong decade, year or country for the film.
- wrong actor: name an actor who is not in the film but could plausibly be.
- misspelled distinctive word: misspell one unusual name or word from the story.
- details mixed up with another film: blend in one detail that belongs to a different film.

Writing style:
- very short fragments: 3 to 9 words, no full sentence, like typed keywords.
- one casual sentence: a single informal sentence.
- long personal story: 40 to 90 words, first person, mentions where or when they saw it.
- Hinglish or another mix: mostly English mixed with Hindi or another Indian language in Latin script (for example "woh movie jisme", "yaar", "andulo"). For non-Indian films, mix in a few Hindi words the way bilingual viewers type.
"""

RULES = """Rules for every query:
- Never use the film's title or any alternate title, and do not use the distinctive words from the title.
- Do not copy phrases from the plot text. Use at most three content words in a row from it. Paraphrase.
- Write what a real person would type into a search box when they cannot remember the name.
- Do not mention that this is a test or explain your choices.
- Never write words like "misspelled", "spelled wrong" or "actor wrong". If the memory error is a misspelling, just write the misspelled word.
- Character names that are also the film's title still give the title away. Describe the character instead.
"""

ADV = """This is an adversarial case. The catalog also has these closely related films (sequels, prequels or remakes): {related}.
Write the query so it clearly points to THIS film and not the related ones: include one or two details that are true of this film only. Do not name any title."""


def movie_block(f: dict, limit_words: int = 330) -> str:
    plot = " ".join((f.get("plot") or "").split()[:limit_words])
    intro = " ".join((f.get("intro") or "").split()[:110])
    return (
        f"Title: {f['title']}\n"
        f"Alternate titles: {', '.join(f.get('alt_titles') or []) or 'none'}\n"
        f"Year: {f.get('year')}\n"
        f"Languages: {', '.join(f.get('languages') or [])}\n"
        f"Countries: {', '.join(f.get('countries') or [])}\n"
        f"Director: {', '.join(f.get('directors') or [])}\n"
        f"Cast: {', '.join((f.get('cast') or [])[:6])}\n"
        f"Intro: {intro}\n"
        f"Plot: {plot}"
    )


def build_prompt(batch: list[dict], films: dict, previous: dict | None = None) -> str:
    parts = [
        "Bingo is a movie search app. People type a description of a film they half remember, often with wrong or fuzzy details.",
        "Below are independent cases. For each case, write ONE query that the described person might type for that film.",
        GUIDE,
        RULES,
    ]
    for i, a in enumerate(batch, 1):
        f = films[a["qid"]]
        parts.append(f"=== Case {i} (id {a['qid']}) ===")
        parts.append(movie_block(f))
        parts.append(
            f"Tuple: remembered clue = {a['clue']}; memory error = {a['error']}; writing style = {a['style']}"
        )
        if a.get("adversarial"):
            parts.append(ADV.format(related="; ".join(
                f"{r['title']} ({r.get('year')}, {', '.join(r.get('languages') or [])})" for r in a["related"][:4])))
        if previous and a["qid"] in previous:
            p = previous[a["qid"]]
            parts.append(f"An earlier attempt was rejected because: {p}. Write a different query that fixes this.")
        parts.append("")
    parts.append(
        'Return only a JSON array with one object per case: [{"id": "<case id>", "query": "<query>"}]'
    )
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--assignments", default=str(WORK / "assignments.jsonl"))
    ap.add_argument("--out", default=str(WORK / "generated.jsonl"))
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--only", default="", help="comma separated qids to regenerate")
    ap.add_argument("--reasons", default="", help="json file qid -> rejection reason")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prefer", default="groq", choices=["groq", "anthropic"])
    args = ap.parse_args()

    films = {f["qid"]: f for f in load_jsonl(DATA / "films.jsonl")}
    assignments = load_jsonl(Path(args.assignments))
    done = {(r["qid"], r["round"]) for r in load_jsonl(Path(args.out))}
    todo = [a for a in assignments if (a["qid"], args.round) not in done]
    if args.only:
        only = set(args.only.split(","))
        todo = [a for a in assignments if a["qid"] in only and (a["qid"], args.round) not in done]
    if args.limit:
        todo = todo[: args.limit]
    reasons = json.loads(Path(args.reasons).read_text()) if args.reasons else None
    if reasons is not None and not args.only:
        # A reasons file lists the rejected cases; only those are regenerated.
        todo = [a for a in todo if a["qid"] in reasons]
    llm = LLM(WORK / "llm_usage.jsonl")
    print(f"{len(todo)} cases to generate for round {args.round}", flush=True)
    for i in range(0, len(todo), args.batch):
        batch = todo[i : i + args.batch]
        prompt = build_prompt(batch, films, reasons)
        text = llm.call(f"generate_r{args.round}", SYSTEM, prompt, max_tokens=700 * len(batch) + 600, temperature=0.9, prefer=args.prefer)
        arr = parse_json(text)
        got = {}
        if isinstance(arr, list):
            for o in arr:
                if isinstance(o, dict) and isinstance(o.get("query"), str):
                    got[str(o.get("id"))] = o["query"].strip()
        rows = []
        for j, a in enumerate(batch):
            q = got.get(a["qid"])
            if q is None and isinstance(arr, list) and len(arr) == len(batch):
                item = arr[j]
                if isinstance(item, dict):
                    v = item.get("query")
                    q = v.strip() or None if isinstance(v, str) else None
                elif isinstance(item, str):
                    q = item.strip() or None
            if q:
                rows.append({"qid": a["qid"], "round": args.round, "query": q, "batch_size": len(batch)})
        append_jsonl(Path(args.out), rows)
        print(f"batch {i // args.batch + 1}: {len(rows)}/{len(batch)} parsed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
