#!/usr/bin/env python3
"""Step 3 of the M2 eval set: filter generated queries.

Plan, Eval design section 1: filter out title leaks, near duplicates, and unrealistic
queries, and use an LLM realism filter that keeps 4 or 5 out of 5.

Code checks (no model):
- title leak: a distinctive word of the film's title or an alternate title appears in the
  query, allowing one typo for words of 5+ letters (a misspelled title is still a leak).
  Title words that are also character or place names still count: BM25 indexes the title,
  so the case would be trivially easy.
- copied plot wording: a run of 5 or more consecutive words shared with the film's intro
  or plot (runs made only of common words ignored).
- meta text: the query talks about the task instead of being a search, for example
  "misspelled", "actor wrong", "title spelled wrong", "Hindi mix".
- near duplicate: word Jaccard similarity (content words) of 0.5 or more with another query.

LLM check: realism from 1 to 5, keep 4 or 5. Scores are saved per (qid, round) so reruns
do not rescore.

Usage:
  python eval/m2/filter.py checks          # code checks on the latest query per case
  python eval/m2/filter.py realism        # LLM realism scores for cases passing code checks
  python eval/m2/filter.py report         # combine, write WORK/filter_status.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, TITLE_STOP, WORK, LLM, jaccard, load_jsonl, longest_shared_run, parse_json, words

META = re.compile(
    r"misspell|mis-spell|\bspelled\b|\bspelling\b|actor wrong|wrong actor name|title (?:is|was|has)|"
    r"hindi mix|english hindi mix|\bmisremember|as a test|dimension",
    re.I,
)
GENERIC_TITLE_WORDS = TITLE_STOP | {"chapter", "part", "story", "the", "s"}


def levenshtein(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 2:
        return 9
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p = d[0]
        d[0] = i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[len(b)]


def title_words(f: dict) -> set[str]:
    tw: set[str] = set()
    for t in [f["title"]] + [x for x in (f.get("alt_titles") or []) if x.isascii() and "http" not in x]:
        tw |= set(words(t))
    return {w for w in tw - GENERIC_TITLE_WORDS if len(w) >= 3 and not w.isdigit()}


def leaks(query: str, f: dict) -> list[str]:
    tw = title_words(f)
    hits = set()
    for qw in set(words(query)):
        for t in tw:
            if qw == t:
                hits.add(t)
            elif len(t) >= 5 and len(qw) >= 4 and levenshtein(qw, t) <= 1:
                hits.add(f"{qw}~{t}")
    return sorted(hits)


def latest_queries(generated: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for g in generated:
        if g["qid"] not in latest or g["round"] >= latest[g["qid"]]["round"]:
            latest[g["qid"]] = g
    return latest


def code_checks(assignments: list[dict], latest: dict[str, dict], films: dict) -> dict[str, list[str]]:
    reasons: dict[str, list[str]] = defaultdict(list)
    for a in assignments:
        q = a["qid"]
        if q not in latest:
            reasons[q].append("no query generated")
            continue
        query = latest[q]["query"]
        f = films[q]
        lk = leaks(query, f)
        if lk:
            reasons[q].append("title leak: " + ", ".join(lk))
        src = (f.get("plot") or "") + " " + (f.get("intro") or "")
        run = longest_shared_run(query, src)
        if run >= 5:
            reasons[q].append(f"copied plot wording: {run} words in a row from the film text")
        m = META.search(query)
        if m:
            reasons[q].append(f"meta text about the task: '{m.group(0)}'")
        if len(words(query)) < 3:
            reasons[q].append("too short: fewer than 3 words")
    ids = [a["qid"] for a in assignments if a["qid"] in latest]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            s = jaccard(latest[ids[i]]["query"], latest[ids[j]]["query"])
            if s >= 0.5:
                reasons[ids[j]].append(f"near duplicate of {ids[i]} (jaccard {s:.2f})")
    return reasons


REALISM_SYSTEM = "You judge whether search queries look like something a real person would type. Reply with JSON only."

REALISM_GUIDE = """Rate how realistic each query is as something a real person would type into a movie search site when they half remember a film but cannot name it.

5 = completely natural, sounds like a real forum post or search.
4 = realistic, with small awkwardness.
3 = understandable but odd: stilted, padded, or includes details a searcher would not write.

Do not judge whether the plot details are true. You may not know the film, and people misremember actors, years and plots, so a wrong or surprising detail is not a reason to lower the score. Very short keyword fragments are a normal way to search and can score 4 or 5 if they read like typed keywords. Mixed languages such as Hinglish are normal too.
2 = clearly artificial: talks about the task, lists instructions, or is incoherent.
1 = not a movie search at all, or nonsense.

Judge the wording and plausibility only. Wrong details, mixed languages, typos and very short fragments are normal for half remembered films and should not lower the score by themselves.
A query that names the film it is looking for is not realistic for this task.
Some cases are deliberately written as a long personal story, 40 to 90 words, first person, mentioning where or when the person saw the film. That is a real way people post on forums like r/tipofmytongue, so do not lower the score just because a query is long or mentions where they watched it. Lower it only if the wording itself is padded, flowery or reads like a critic's review.

Examples:
- "woh movie jisme ek aadmi roz same din jeeta hai" -> 5
- "guy writes notes on his body because he forgets everything, I think from the 90s" -> 5
- "kabaddi player rescues girl from faction leader, airport escape" -> 4 (typed keywords, normal search)
- "student gets into crazy adventures 1975 USA" -> 3 (generic filler, reads padded rather than remembered)
- "I gotta make it, I gotta make it, \"Hapyness\" misspelled" -> 2 (talks about the spelling instead of searching)
"""


def realism(todo: list[tuple[str, str]], scores_path: Path, batch: int = 10) -> None:
    done = {(r["qid"], r["round"]) for r in load_jsonl(scores_path)}
    todo = [t for t in todo if (t[0]["qid"], t[0]["round"]) not in done]
    llm = LLM(WORK / "llm_usage.jsonl")
    print(f"{len(todo)} queries to score", flush=True)
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        lines = [REALISM_GUIDE, "Score these queries:"]
        for g, _ in chunk:
            lines.append(json.dumps({"id": g["qid"], "query": g["query"]}, ensure_ascii=False))
        lines.append('Return only a JSON array: [{"id": "<id>", "score": <1-5>, "reason": "<short reason>"}]')
        text = llm.call("realism", REALISM_SYSTEM, "\n".join(lines), max_tokens=220 * len(chunk) + 400,
                        temperature=0.0, prefer="anthropic")
        arr = parse_json(text)
        if not isinstance(arr, list):
            # Truncated reply: salvage every complete object.
            objs = []
            dec = json.JSONDecoder()
            pos = 0
            while True:
                k = text.find("{", pos)
                if k == -1:
                    break
                try:
                    o, end = dec.raw_decode(text[k:])
                    objs.append(o)
                    pos = k + end
                except json.JSONDecodeError:
                    pos = k + 1
            arr = objs or None
        if not isinstance(arr, list):
            (WORK / "realism_unparsed.txt").open("a", encoding="utf-8").write(text + "\n=====\n")
        rows = []
        by_id = {}
        if isinstance(arr, list):
            for o in arr:
                if isinstance(o, dict) and "id" in o:
                    by_id[str(o["id"])] = o
        for j, (g, _) in enumerate(chunk):
            o = by_id.get(g["qid"])
            if o is None and isinstance(arr, list) and len(arr) == len(chunk) and isinstance(arr[j], dict):
                o = arr[j]
            if o is None:
                continue
            try:
                score = int(o.get("score"))
            except (TypeError, ValueError):
                continue
            rows.append({"qid": g["qid"], "round": g["round"], "score": score,
                         "reason": str(o.get("reason") or "")[:300],
                         "judge": getattr(llm, "last_model", None)})
        with open(scores_path, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"realism batch {i // batch + 1}: {len(rows)}/{len(chunk)} scored", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["checks", "realism", "report"])
    args = ap.parse_args()
    films = {f["qid"]: f for f in load_jsonl(DATA / "films.jsonl")}
    assignments = load_jsonl(WORK / "assignments.jsonl")
    latest = latest_queries(load_jsonl(WORK / "generated.jsonl"))
    reasons = code_checks(assignments, latest, films)
    if args.cmd == "checks":
        for a in assignments:
            if a["qid"] in reasons:
                print(a["qid"], a["split"], "|", films[a["qid"]]["title"], "|", latest.get(a["qid"], {}).get("query", ""),
                      "|", "; ".join(reasons[a["qid"]]))
        print(f"{len(reasons)} of {len(assignments)} rejected by code checks")
        return 0
    if args.cmd == "realism":
        todo = [(latest[a["qid"]], a) for a in assignments if a["qid"] in latest and a["qid"] not in reasons]
        realism(todo, WORK / "realism.jsonl")
        return 0
    scores = {}
    for r in load_jsonl(WORK / "realism.jsonl"):
        scores[(r["qid"], r["round"])] = r
    status = {}
    for a in assignments:
        q = a["qid"]
        g = latest.get(q)
        rs = list(reasons.get(q, []))
        sc = scores.get((q, g["round"])) if g else None
        if not rs and sc is None:
            rs.append("realism not scored yet")
        elif not rs and sc["score"] < 4:
            rs.append(f"realism {sc['score']}: {sc['reason']}")
        status[q] = {"round": g["round"] if g else None, "query": g["query"] if g else None,
                     "realism": sc["score"] if sc else None, "accepted": not rs, "reasons": rs}
    (WORK / "filter_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=1))
    acc = sum(1 for s in status.values() if s["accepted"])
    print(f"accepted {acc} of {len(status)}")
    from collections import Counter
    print(Counter(r.split(":")[0] for s in status.values() for r in s["reasons"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
