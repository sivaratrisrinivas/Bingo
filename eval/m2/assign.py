#!/usr/bin/env python3
"""Step 1 of the M2 eval set: pick movies and assign dimension tuples.

Sampling (plan, Eval design section 1): movies evenly across popular, mid and obscure,
and across Indian and global films. Popularity is the Wikidata sitelink count, split into
tertiles within each region because Indian films have fewer sitelinks overall.

Quotas per region and popularity tier (40 movies):
  Indian: 6 or 7 per language bucket (Hindi, Telugu, Tamil, Malayalam, Kannada, other)
  Global: 32 English language, 8 other languages
Of the 240, 20 are adversarial franchise cases: the target has a sequel, prequel or remake
in the catalog, and the query must give a detail that identifies the right one.

Each movie gets one tuple (remembered clue, memory error, writing style). The 20 starter
tuples from the plan are used first, then tuples written by an LLM, spread so every value
of every dimension is well covered. Each tuple is used the same number of times in dev
and test where possible, and the split is by movie.

Output: WORK/assignments.jsonl and eval/m2/tuples.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLUES, DATA, ERRORS, HERE, STARTER_TUPLES, STYLES, WORK, LLM, load_jsonl, parse_json, write_jsonl

SEED = 20261230
# (qid, qid) pairs wrongly linked by intro matching, found by reading the intro sentences:
# "remake of the 1984 film of the same name following ..." matched the film "Following";
# "A reboot of the Witch Mountain franchise" matched "The Witch";
# "A sequel to Resurrection was planned ... earth-set script" matched "Earth".
FALSE_LINKS = [("Q327685", "Q685817"), ("Q922006", "Q19057481"), ("Q2561440", "Q458314")]
INDIAN_BUCKETS = ["Hindi", "Telugu", "Tamil", "Malayalam", "Kannada", "other Indian languages"]

TUPLE_PROMPT = """We are designing test queries for Bingo, a movie search app where people describe a film they half remember but cannot name.

Each test case is a tuple of three dimension values:
- Remembered clue: what the person remembers. Values: {clues}
- Memory error: how their memory is off. Values: {errors}
- Writing style: how they type it. Values: {styles}

These 20 tuples are already chosen:
{existing}

Write 24 more tuples in the same format. Rules:
- Do not repeat any tuple above or each other.
- Spread values across all three dimensions. Use every value of every dimension at least twice.
- Prefer combinations that real people plausibly produce. For example, a misremembered line is often typed as a short fragment, and a long personal story often carries a wrong detail.
- Include at least 4 tuples with the style "Hinglish or another mix" and at least 4 with "very short fragments".

Return only a JSON array of objects: [{{"clue": "...", "error": "...", "style": "..."}}]"""


def roman(t: str) -> str:
    return t


def find_franchises(films: list[dict]) -> dict[str, list[dict]]:
    """Map qid -> other catalog films that are sequels, prequels or remakes of it.

    Two signals: the intro says "sequel to", "prequel to", "remake of" or "reboot of" and the
    first catalog title after that phrase is the related film; or two films share the same title
    (remakes). Title matching takes the longest catalog title at the earliest position, and
    ignores titles under 4 characters or made only of digits, which caused false matches.
    """
    bytitle: dict[str, list[dict]] = defaultdict(list)
    for f in films:
        bytitle[f["title"].strip().lower()].append(f)
    titles = sorted(bytitle, key=len, reverse=True)
    pat = re.compile(r"(?<![\w])(" + "|".join(re.escape(t) for t in titles if len(t) >= 4 and not t.isdigit())
                     + r")(?![\w])")
    related: dict[str, list[dict]] = defaultdict(list)

    def link(a: dict, b: dict) -> None:
        if b["qid"] != a["qid"] and all(x["qid"] != b["qid"] for x in related[a["qid"]]):
            related[a["qid"]].append(b)

    for f in films:
        intro = (f["intro"] or "").lower()
        for m in re.finditer(r"\b(sequel to|prequel to|remake of|reboot of)\b", intro):
            mm = pat.search(intro[m.end() : m.end() + 140])
            rest = intro[m.end() + mm.end() : m.end() + mm.end() + 3] if mm else ""
            # Skip possessives such as "remake of Mukul S. Anand's 1990 film", where the name is a person.
            if mm and mm.start() < 60 and not rest.startswith(("'s", "’s")):
                for g in bytitle[mm.group(1)]:
                    link(f, g)
                    link(g, f)
        for g in bytitle[f["title"].strip().lower()]:
            link(f, g)
    return related


def popularity_tiers(films: list[dict]) -> dict[str, str]:
    tier = {}
    for region in ("indian", "global"):
        group = sorted((f for f in films if f["selection_source"] == region), key=lambda f: (f["sitelinks"], f["qid"]))
        n = len(group)
        for i, f in enumerate(group):
            tier[f["qid"]] = "obscure" if i < n // 3 else ("mid" if i < 2 * n // 3 else "popular")
    return tier


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-llm-tuples", action="store_true")
    args = ap.parse_args()
    rng = random.Random(SEED)
    films = load_jsonl(DATA / "films.jsonl")
    tier = popularity_tiers(films)
    related = find_franchises(films)
    by_qid = {f["qid"]: f for f in films}

    # LLM tuples
    tuples_path = HERE / "tuples.json"
    if tuples_path.exists():
        tuples = json.loads(tuples_path.read_text())
    else:
        tuples = {"starter": [dict(n=n, clue=c, error=e, style=s, origin="plan starter set") for n, c, e, s in STARTER_TUPLES],
                  "llm": []}
        if not args.skip_llm_tuples:
            llm = LLM(WORK / "llm_usage.jsonl")
            existing = "\n".join(f"{n}. ({c}; {e}; {s})" for n, c, e, s in STARTER_TUPLES)
            out = llm.call("tuples", "You design evaluation datasets. Reply with JSON only.",
                           TUPLE_PROMPT.format(clues=CLUES, errors=ERRORS, styles=STYLES, existing=existing),
                           max_tokens=2500, temperature=0.9)
            arr = parse_json(out) or []
            seen = {(c, e, s) for _, c, e, s in STARTER_TUPLES}
            for t in arr:
                key = (t.get("clue"), t.get("error"), t.get("style"))
                if key[0] in CLUES and key[1] in ERRORS and key[2] in STYLES and key not in seen:
                    seen.add(key)
                    tuples["llm"].append(dict(clue=key[0], error=key[1], style=key[2], origin="LLM"))
        tuples_path.write_text(json.dumps(tuples, indent=1, ensure_ascii=False) + "\n")
    all_tuples = tuples["starter"] + tuples["llm"]
    for i, t in enumerate(all_tuples, 1):
        t["tuple_id"] = f"t{i:02d}"

    # Sample movies
    chosen: list[dict] = []
    used: set[str] = set()

    def pick(cands: list[dict], k: int) -> list[dict]:
        cands = [c for c in cands if c["qid"] not in used]
        got = rng.sample(cands, k)
        used.update(c["qid"] for c in got)
        return got

    # Drop links that manual inspection of the intro text showed to be false matches.
    for a, b in FALSE_LINKS:
        related[a] = [g for g in related.get(a, []) if g["qid"] != b]
        related[b] = [g for g in related.get(b, []) if g["qid"] != a]
    related = {k: v for k, v in related.items() if v}

    # adversarial franchise movies: 10 Indian, 10 global, spread over tiers
    franchise = [f for f in films if f["qid"] in related and len(f.get("plot") or "") > 200]
    adv: list[dict] = []
    for region in ("indian", "global"):
        for tr in ("popular", "mid", "obscure"):
            cands = [f for f in franchise if f["selection_source"] == region and tier[f["qid"]] == tr]
            k = 4 if tr == "popular" else 3
            adv.extend(pick(cands, k))
    adv_ids = {f["qid"] for f in adv}

    for tr in ("popular", "mid", "obscure"):
        # Indian: fill buckets to about 20 each overall
        adv_here = [f for f in adv if f["selection_source"] == "indian" and tier[f["qid"]] == tr]
        need = 40 - len(adv_here)
        counts = Counter(f.get("indian_bucket") for f in chosen + adv if f["selection_source"] == "indian")
        for _ in range(need):
            # Language buckets are uneven across popularity tiers (all Hindi films fall in the
            # popular tier), so pick the least used bucket that still has films in this tier.
            avail = [b for b in INDIAN_BUCKETS if any(
                f["selection_source"] == "indian" and tier[f["qid"]] == tr and f.get("indian_bucket") == b
                and f["qid"] not in used for f in films)]
            bucket = min(avail, key=lambda b: (counts[b], INDIAN_BUCKETS.index(b)))
            cands = [f for f in films if f["selection_source"] == "indian" and tier[f["qid"]] == tr
                     and f.get("indian_bucket") == bucket]
            f = pick(cands, 1)[0]
            counts[bucket] += 1
            chosen.append(f)
        adv_here = [f for f in adv if f["selection_source"] == "global" and tier[f["qid"]] == tr]
        n_eng_adv = sum(1 for f in adv_here if (f["languages"] or [""])[0] in ("English", "American English"))
        eng_need = 32 - n_eng_adv
        oth_need = 8 - (len(adv_here) - n_eng_adv)
        chosen.extend(pick([f for f in films if f["selection_source"] == "global" and tier[f["qid"]] == tr
                            and (f["languages"] or [""])[0] in ("English", "American English")], eng_need))
        chosen.extend(pick([f for f in films if f["selection_source"] == "global" and tier[f["qid"]] == tr
                            and (f["languages"] or [""])[0] not in ("English", "American English")], oth_need))
    chosen.extend(adv)
    assert len(chosen) == 240, len(chosen)

    # Split by movie, stratified by region, tier, adversarial flag: half dev, half test.
    strata = defaultdict(list)
    for f in chosen:
        strata[(f["selection_source"], tier[f["qid"]], f["qid"] in adv_ids)].append(f)
    split = {}
    for key, members in sorted(strata.items()):
        members = sorted(members, key=lambda f: f["qid"])
        rng.shuffle(members)
        half = len(members) // 2
        for i, f in enumerate(members):
            split[f["qid"]] = "dev" if i < half else "test"
    # fix odd strata totals so each region has 60/60
    for region in ("indian", "global"):
        ids = [f["qid"] for f in chosen if f["selection_source"] == region]
        dev = [q for q in ids if split[q] == "dev"]
        while len(dev) > 60:
            q = dev.pop()
            split[q] = "test"
        while sum(1 for q in ids if split[q] == "dev") < 60:
            q = next(q for q in ids if split[q] == "test")
            split[q] = "dev"

    # Assign tuples: balance dimension values, and give each tuple to dev and test evenly.
    order = sorted(chosen, key=lambda f: (split[f["qid"]], f["qid"]))
    rng.shuffle(order)
    tuple_use = {sp: Counter() for sp in ("dev", "test")}
    dim_use = {sp: Counter() for sp in ("dev", "test")}
    assigned = {}
    for f in order:
        sp = split[f["qid"]]
        best = None
        cands = list(all_tuples)
        rng.shuffle(cands)
        for t in cands:
            score = (3 * tuple_use[sp][t["tuple_id"]] + dim_use[sp]["c:" + t["clue"]] / 2
                     + dim_use[sp]["e:" + t["error"]] / 2 + dim_use[sp]["s:" + t["style"]] / 2)
            if best is None or score < best[0]:
                best = (score, t)
        t = best[1]
        assigned[f["qid"]] = t
        tuple_use[sp][t["tuple_id"]] += 1
        dim_use[sp]["c:" + t["clue"]] += 1
        dim_use[sp]["e:" + t["error"]] += 1
        dim_use[sp]["s:" + t["style"]] += 1

    rows = []
    for f in sorted(chosen, key=lambda f: (split[f["qid"]], f["selection_source"], f["qid"])):
        t = assigned[f["qid"]]
        is_adv = f["qid"] in adv_ids
        rows.append({
            "qid": f["qid"],
            "title": f["title"],
            "split": split[f["qid"]],
            "adversarial": is_adv,
            "related": [{"qid": g["qid"], "title": g["title"], "year": g.get("year"),
                         "languages": g.get("languages"), "cast": (g.get("cast") or [])[:4]}
                        for g in related.get(f["qid"], [])] if is_adv else [],
            "region": f["selection_source"],
            "popularity": tier[f["qid"]],
            "sitelinks": f["sitelinks"],
            "indian_bucket": f.get("indian_bucket"),
            "language": (f.get("languages") or ["unknown"])[0] if f.get("languages") else "unknown",
            "languages": f.get("languages") or [],
            "tuple_id": t["tuple_id"],
            "clue": t["clue"],
            "error": t["error"],
            "style": t["style"],
        })
    write_jsonl(WORK / "assignments.jsonl", rows)
    print("tuples:", len(all_tuples), "starter", len(tuples["starter"]), "llm", len(tuples["llm"]))
    for sp in ("dev", "test"):
        sub = [r for r in rows if r["split"] == sp]
        print(sp, len(sub), Counter(r["region"] for r in sub), Counter(r["popularity"] for r in sub),
              "adv", sum(r["adversarial"] for r in sub))
    print("indian buckets", Counter(r["indian_bucket"] for r in rows if r["region"] == "indian"))
    print("clues", Counter(r["clue"] for r in rows))
    print("errors", Counter(r["error"] for r in rows))
    print("styles", Counter(r["style"] for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
