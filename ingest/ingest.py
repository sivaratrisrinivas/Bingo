#!/usr/bin/env python3
"""Build the Bingo film catalog from Wikidata (CC0) and English Wikipedia (CC BY-SA 4.0).

Steps, each resumable:
  1. select   pick films by Wikidata sitelink count, with a reserved quota for Indian films
  2. fetch    get Wikidata facts and the Wikipedia intro and Plot section, in batches
  3. chunk    build at most two chunks per film and write chunks.jsonl
  4. embed    embed only chunks whose content hash changed (Cloudflare is stubbed until a key exists)

Output goes to --out (default /workspace/bingo-data). Nothing here is committed to git.

Example:
  python ingest/ingest.py all --sample 100 --out /workspace/bingo-data/sample100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wikimedia import WIKIDATA_API, WIKIPEDIA_API, WikimediaClient

DEFAULT_OUT = "/workspace/bingo-data"
TARGET_TOTAL = 5000
INDIAN_QUOTA = 1000
CHUNK_WORDS = 350
MIN_PLOT_WORDS = 50  # shorter Plot sections count as stubs and are skipped
MAIN_CAST = 6
EMBED_MODEL = "@cf/baai/bge-m3"
EMBED_DIM = 1024

# Original-language values that mark an Indian film. Country of origin (P495) India is also used,
# but only together with one of these languages or no language, so co-productions in English
# such as Hollywood films partly funded from India do not take Indian quota slots.
INDIAN_LANGUAGES = {
    "Q1568": "Hindi",
    "Q8097": "Telugu",
    "Q5885": "Tamil",
    "Q36236": "Malayalam",
    "Q33673": "Kannada",
    "Q9610": "Bengali",
    "Q1571": "Marathi",
    "Q58635": "Punjabi",
    "Q5137": "Gujarati",
    "Q33810": "Odia",
    "Q29401": "Assamese",
    "Q1617": "Urdu",
    "Q58680": "Bhojpuri",
    "Q34251": "Konkani",
    "Q13267": "Tulu",
    "Q33681": "Kashmiri",
    "Q33976": "Sanskrit",
    "Q13358": "Manipuri",
    "Q56479": "Santali",
    "Q36109": "Maithili",
    "Q58635x": "unused",
}
INDIAN_LANGUAGES.pop("Q58635x")
INDIA = "Q668"
FILM = "Q11424"

# The reserved Indian slots are split across language buckets so the catalog is not mostly
# Hindi. Shares are of the Indian quota. Within a bucket, films are taken by sitelink count.
INDIAN_BUCKETS = {
    "Telugu": ["Q8097"],
    "Hindi": ["Q1568"],
    "Tamil": ["Q5885"],
    "Malayalam": ["Q36236"],
    "Kannada": ["Q33673"],
    "other Indian languages": [],  # filled below with the remaining Indian languages
}
NAMED_BUCKET_LANGS = {q for name, ids in INDIAN_BUCKETS.items() for q in ids}
INDIAN_BUCKETS["other Indian languages"] = [q for q in INDIAN_LANGUAGES if q not in NAMED_BUCKET_LANGS]
INDIAN_BUCKET_SHARES = {
    "Telugu": 0.18,
    "Hindi": 0.22,
    "Tamil": 0.18,
    "Malayalam": 0.16,
    "Kannada": 0.14,
    "other Indian languages": 0.12,
}
SELECTION_VERSION = 2


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_json(path: Path, default):
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    os.replace(tmp, path)


def qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


# ---------------------------------------------------------------- selection

GLOBAL_QUERY = """
SELECT ?film ?sitelinks ?article WHERE {
  ?film wdt:P31 wd:Q11424; wikibase:sitelinks ?sitelinks.
  FILTER(?sitelinks >= %d)
  ?article schema:about ?film; schema:isPartOf <https://en.wikipedia.org/>.
}
ORDER BY DESC(?sitelinks)
LIMIT %d
"""

INDIAN_QUERY = """
SELECT ?film ?sitelinks ?article WHERE {
  ?film wdt:P31 wd:Q11424; wikibase:sitelinks ?sitelinks.
  { ?film wdt:P495 wd:Q668 } UNION { ?film wdt:P364 ?l . VALUES ?l { %s } }
  ?article schema:about ?film; schema:isPartOf <https://en.wikipedia.org/>.
}
ORDER BY DESC(?sitelinks)
LIMIT %d
"""


def sparql_rows(client: WikimediaClient, query: str) -> list[dict]:
    rows = []
    for b in client.sparql(query):
        title = unquote(b["article"]["value"].split("/wiki/", 1)[-1]).replace("_", " ")
        rows.append({"qid": qid(b["film"]["value"]), "sitelinks": int(b["sitelinks"]["value"]), "enwiki_title": title})
    # Stable order: sitelinks descending, then QID number ascending.
    rows.sort(key=lambda r: (-r["sitelinks"], int(r["qid"][1:])))
    seen, out = set(), []
    for r in rows:
        if r["qid"] not in seen:
            seen.add(r["qid"])
            out.append(r)
    return out


def global_candidates(client: WikimediaClient, out: Path, need: int) -> list[dict]:
    cache = out / "candidates_global.json"
    cached = read_json(cache, None)
    if cached and len(cached["rows"]) >= need:
        return cached["rows"]
    for threshold in (28, 26, 24, 20, 15, 10):
        rows = sparql_rows(client, GLOBAL_QUERY % (threshold, max(need * 3, 15000)))
        print(f"global candidates with sitelinks >= {threshold}: {len(rows)}", flush=True)
        if len(rows) >= need:
            write_json(cache, {"threshold": threshold, "rows": rows})
            return rows
    write_json(cache, {"threshold": threshold, "rows": rows})
    return rows


BUCKET_QUERY = """
SELECT ?film ?sitelinks ?article WHERE {
  ?film wdt:P31 wd:Q11424; wdt:P495 wd:Q668; wikibase:sitelinks ?sitelinks.
  ?film wdt:P364 ?l . VALUES ?l { %s }
  %s
  ?article schema:about ?film; schema:isPartOf <https://en.wikipedia.org/>.
}
ORDER BY DESC(?sitelinks)
LIMIT %d
"""


def bucket_targets(quota: int) -> dict[str, int]:
    targets = {name: int(quota * share) for name, share in INDIAN_BUCKET_SHARES.items()}
    # Give rounding leftovers to the largest buckets first, in a fixed order.
    order = sorted(INDIAN_BUCKET_SHARES, key=lambda n: (-INDIAN_BUCKET_SHARES[n], n))
    i = 0
    while sum(targets.values()) < quota:
        targets[order[i % len(order)]] += 1
        i += 1
    return targets


def indian_bucket_candidates(client: WikimediaClient, out: Path, quota: int) -> dict[str, list[dict]]:
    cache = out / "candidates_indian_buckets.json"
    cached = read_json(cache, None)
    need = max(quota, 50)
    if cached and all(len(cached.get(name, [])) >= min(need, cached.get("_limit", 0)) for name in INDIAN_BUCKETS):
        return {name: cached[name] for name in INDIAN_BUCKETS}
    result = {}
    limit = max(quota * 2, 600)
    for name, langs in INDIAN_BUCKETS.items():
        values = " ".join(f"wd:{q}" for q in langs)
        exclude = ""
        if name == "other Indian languages":
            named = " ".join(f"wd:{q}" for q in sorted(NAMED_BUCKET_LANGS))
            exclude = f"FILTER NOT EXISTS {{ ?film wdt:P364 ?named . VALUES ?named {{ {named} }} }}"
        rows = sparql_rows(client, BUCKET_QUERY % (values, exclude, limit))
        print(f"indian bucket {name}: {len(rows)} candidates", flush=True)
        result[name] = rows
    write_json(cache, {**result, "_limit": limit})
    return result


def stage_select(client: WikimediaClient, out: Path, total: int, indian_quota: int) -> dict:
    path = out / "selection.json"
    sel = read_json(path, None)
    if sel and sel["total"] == total and sel["indian_quota"] == indian_quota and sel.get("version") == SELECTION_VERSION:
        return sel
    if sel and (sel.get("indian_kept") or sel.get("global_kept")):
        raise SystemExit(
            "selection.json was built by an older selection method and already has fetched films. "
            "Use a new output folder instead of mixing selections."
        )
    # Over-select so films skipped later (no plot, disambiguation) can be replaced.
    g = global_candidates(client, out, int(total * 1.5))
    buckets = indian_bucket_candidates(client, out, indian_quota)
    sel = {
        "version": SELECTION_VERSION,
        "created": now(),
        "total": total,
        "indian_quota": indian_quota,
        "bucket_targets": bucket_targets(indian_quota),
        "global": g,
        "indian_buckets": buckets,
        "checked": {},  # qid -> "kept" | skip reason
        "indian_kept": [],
        "indian_bucket_kept": {name: [] for name in INDIAN_BUCKETS},
        "global_kept": [],
    }
    write_json(path, sel)
    return sel


# ---------------------------------------------------------------- Wikidata facts


def claim_ids(entity: dict, prop: str) -> list[str]:
    out = []
    for c in entity.get("claims", {}).get(prop, []):
        if c.get("rank") == "deprecated":
            continue
        snak = c.get("mainsnak", {})
        if snak.get("snaktype") != "value":
            continue
        val = snak["datavalue"]["value"]
        if isinstance(val, dict) and "id" in val:
            out.append(val["id"])
    return out


def claim_year(entity: dict) -> int | None:
    years = []
    for c in entity.get("claims", {}).get("P577", []):
        if c.get("rank") == "deprecated":
            continue
        snak = c.get("mainsnak", {})
        if snak.get("snaktype") != "value":
            continue
        t = snak["datavalue"]["value"].get("time", "")
        m = re.match(r"([+-])(\d+)-", t)
        if m and m.group(1) == "+":
            precision = snak["datavalue"]["value"].get("precision", 9)
            if precision >= 9:
                years.append(int(m.group(2)))
    return min(years) if years else None


def indian_bucket(entity: dict) -> str | None:
    """Bucket for an Indian film: the first named southern or Hindi language it lists, else other."""
    if not is_indian(entity):
        return None
    langs = claim_ids(entity, "P364")
    # Wikidata lists the main language first in most cases, so use the first Indian language.
    # A Hindi film that also lists Tamil, such as Chennai Express, stays in the Hindi bucket.
    for lang in langs:
        if lang not in INDIAN_LANGUAGES:
            continue
        for name in ("Telugu", "Tamil", "Malayalam", "Kannada", "Hindi"):
            if lang in INDIAN_BUCKETS[name]:
                return name
        return "other Indian languages"
    return "other Indian languages"


def is_indian(entity: dict) -> bool:
    """Indian film: made in India and in an Indian language (or with no language recorded).

    Films only partly in an Indian language but made elsewhere, such as Slumdog Millionaire,
    do not take a reserved slot. They can still enter through the global sitelink ranking.
    """
    langs = claim_ids(entity, "P364")
    countries = claim_ids(entity, "P495")
    has_indian_language = any(l in INDIAN_LANGUAGES for l in langs)
    if INDIA in countries:
        return has_indian_language or not langs
    if not countries:
        return has_indian_language
    return False


def fetch_entities(client: WikimediaClient, ids: list[str]) -> dict:
    out = {}
    for i in range(0, len(ids), 50):
        batch = ids[i : i + 50]
        data = client.api(
            WIKIDATA_API,
            {
                "action": "wbgetentities",
                "ids": "|".join(batch),
                "props": "labels|aliases|claims|sitelinks|info",
                "languages": "en|mul",
                "sitefilter": "enwiki",
            },
        )
        _raise_api_error(data, "wbgetentities")
        out.update(data.get("entities", {}))
    return out


def label_of(entity: dict) -> str | None:
    labels = entity.get("labels", {})
    for lang in ("en", "mul"):
        if lang in labels:
            return labels[lang]["value"]
    return None


def fetch_labels(client: WikimediaClient, ids: set[str], cache: dict) -> None:
    missing = sorted(i for i in ids if i not in cache)
    for i in range(0, len(missing), 50):
        batch = missing[i : i + 50]
        data = client.api(
            WIKIDATA_API,
            {"action": "wbgetentities", "ids": "|".join(batch), "props": "labels", "languages": "en|mul"},
        )
        _raise_api_error(data, "wbgetentities")
        for k, e in data.get("entities", {}).items():
            cache[k] = label_of(e)


# ---------------------------------------------------------------- Wikipedia text

PLOT_HEADINGS = {"plot", "plot summary", "synopsis", "plot synopsis", "story", "the plot", "summary", "premise"}


def _raise_api_error(data: dict, action: str) -> None:
    """Wikimedia can report an error inside an HTTP 200 response. Do not treat that as missing films."""
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        code = err.get("code") if isinstance(err, dict) else err
        raise RuntimeError(f"Wikimedia {action} returned an error: {code}")


def fetch_wikitext(client: WikimediaClient, titles: list[str]) -> dict[str, dict]:
    """Return requested title -> {title, revid, wikitext} following normalization, redirects and continuation."""
    result: dict[str, dict] = {}
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        params = {
            "action": "query",
            "titles": "|".join(batch),
            "prop": "revisions|pageprops",
            "ppprop": "disambiguation",
            "rvprop": "ids|content",
            "rvslots": "main",
            "redirects": "1",
        }
        alias = {title: title for title in batch}
        pages: dict = {}
        continued: set = set()
        for _ in range(50):
            data = client.api(WIKIPEDIA_API, dict(params))
            _raise_api_error(data, "query")
            q = data.get("query", {})
            for n in q.get("normalized", []):
                for src, dst in list(alias.items()):
                    if dst == n["from"]:
                        alias[src] = n["to"]
            for r in q.get("redirects", []):
                for src, dst in list(alias.items()):
                    if dst == r["from"]:
                        alias[src] = r["to"]
            for p in q.get("pages", []):
                title = p.get("title")
                old = pages.get(title)
                if old is None:
                    pages[title] = dict(p)
                elif "revisions" not in old and "revisions" in p:
                    old.update(p)
            cont = data.get("continue")
            if not cont:
                break
            # Pages whose content did not fit in this response come back in a later one.
            for p in q.get("pages", []):
                if "revisions" not in p and not p.get("missing"):
                    continued.add(p.get("title"))
            params.update(cont)
        else:
            raise RuntimeError("Wikipedia query continuation did not finish")
        for src, dst in alias.items():
            p = pages.get(dst)
            if p is not None and "revisions" not in p and not p.get("missing") and dst in continued:
                raise RuntimeError(f"Wikipedia did not return the content of {dst}")
            if not p or p.get("missing") or "revisions" not in p:
                result[src] = {"missing": True, "title": dst}
                continue
            rev = p["revisions"][0]
            result[src] = {
                "title": p["title"],
                "pageid": p.get("pageid"),
                "revid": rev.get("revid"),
                "wikitext": rev.get("slots", {}).get("main", {}).get("content", ""),
                "disambiguation": "disambiguation" in p.get("pageprops", {}),
            }
    return result


def strip_balanced(text: str, open_: str, close: str) -> str:
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith(open_, i):
            depth += 1
            i += len(open_)
        elif depth and text.startswith(close, i):
            depth -= 1
            i += len(close)
        else:
            if not depth:
                out.append(text[i])
            i += 1
    return "".join(out)


FILE_LINK = re.compile(r"\[\[(?:File|Image|Category)\s*:[^\[\]]*(?:\[\[[^\[\]]*\]\][^\[\]]*)*\]\]", re.IGNORECASE)


def clean_wikitext(text: str) -> str:
    text = re.sub(r"(?s)<!--.*?-->", "", text)
    text = re.sub(r"(?is)<ref[^>/]*/>", "", text)
    text = re.sub(r"(?is)<ref[^>]*>.*?</ref>", "", text)
    text = re.sub(r"(?is)<(gallery|table|math|score|timeline)[^>]*>.*?</\1>", "", text)
    for _ in range(3):
        text = FILE_LINK.sub("", text)
    text = strip_balanced(text, "{{", "}}")
    text = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", text)
    text = re.sub(r"\[(?:https?:)?//\S+\s+([^\]]*)\]", r"\1", text)
    text = re.sub(r"\[(?:https?:)?//\S+\]", "", text)
    text = re.sub(r"(?s)<[^>]+>", "", text)
    text = text.replace("'''", "").replace("''", "")
    text = re.sub(r"(?m)^[*#:;]+\s*", "", text)
    text = re.sub(r"(?m)^=+\s*(.*?)\s*=+\s*$", r"\1", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


HEADING = re.compile(r"(?m)^(={2,6})\s*(.+?)\s*\1\s*$")


def split_sections(wikitext: str) -> tuple[str, list[tuple[int, str, str]]]:
    matches = list(HEADING.finditer(wikitext))
    lead = wikitext[: matches[0].start()] if matches else wikitext
    sections = []
    for i, m in enumerate(matches):
        level = len(m.group(1))
        end = len(wikitext)
        for n in matches[i + 1 :]:
            if len(n.group(1)) <= level:
                end = n.start()
                break
        sections.append((level, m.group(2).strip(), wikitext[m.end() : end]))
    return lead, sections


def extract_intro_plot(wikitext: str) -> tuple[str, str, str | None]:
    lead, sections = split_sections(wikitext)
    intro = clean_wikitext(lead)
    for _, heading, body in sections:
        h = clean_wikitext(heading).lower()
        if h in PLOT_HEADINGS:
            return intro, clean_wikitext(body), h
    return intro, "", None


def words(text: str) -> list[str]:
    return text.split()


# ---------------------------------------------------------------- fetch stage


# Characters that are valid in a URL path. Unicode letters are kept readable; browsers encode them.
_WIKIPEDIA_SAFE = set("/:@!$&'()*+,;=-._~")


def wikipedia_url(title: str) -> str:
    """Build an article URL, encoding characters such as ? and % that would change the address."""
    chars = []
    for ch in title.replace(" ", "_"):
        if (ch.isascii() and ch.isalnum()) or ch in _WIKIPEDIA_SAFE or (not ch.isascii() and ch.isprintable()):
            chars.append(ch)
        else:
            chars.append(quote(ch, safe=""))
    return "https://en.wikipedia.org/wiki/" + "".join(chars)


def build_record(qid_: str, entity: dict, page: dict, labels: dict, source: str) -> tuple[dict | None, str | None]:
    if "missing" in entity:
        return None, "wikidata item missing"
    if page.get("missing"):
        return None, "no English Wikipedia article"
    if page.get("disambiguation"):
        return None, "Wikipedia page is a disambiguation page"
    intro, plot, heading = extract_intro_plot(page["wikitext"])
    if not plot:
        return None, "no plot section"
    if len(words(plot)) < MIN_PLOT_WORDS:
        return None, f"plot stub under {MIN_PLOT_WORDS} words"
    if not intro:
        return None, "empty intro"
    title = page["title"]
    display = re.sub(r"\s*\((?:\d{4}\s+)?(?:[\w-]+\s+)*film\)$", "", title)
    aliases = [a["value"] for a in entity.get("aliases", {}).get("en", [])]
    alt = []
    for c in entity.get("claims", {}).get("P1476", []):
        snak = c.get("mainsnak", {})
        if snak.get("snaktype") == "value" and c.get("rank") != "deprecated":
            alt.append(snak["datavalue"]["value"]["text"])
    label = label_of(entity)
    alt_titles = []
    for t in [label, *alt, *aliases]:
        if t and t != display and t != title and t not in alt_titles:
            alt_titles.append(t)
    lang_ids = claim_ids(entity, "P364")
    directors = [labels.get(i) for i in claim_ids(entity, "P57")]
    cast_ids = claim_ids(entity, "P161")
    cast = [labels.get(i) for i in cast_ids[:MAIN_CAST]]
    record = {
        "qid": qid_,
        "wikidata_revid": entity.get("lastrevid"),
        "wikipedia_title": title,
        "wikipedia_pageid": page.get("pageid"),
        "wikipedia_revid": page.get("revid"),
        "wikipedia_url": wikipedia_url(title),
        "title": display,
        "alt_titles": alt_titles,
        "year": claim_year(entity),
        "language_ids": lang_ids,
        "languages": [labels.get(i) or i for i in lang_ids],
        "countries": [labels.get(i) or i for i in claim_ids(entity, "P495")],
        "directors": [d for d in directors if d],
        "cast": [c for c in cast if c],
        "cast_ids": cast_ids[:MAIN_CAST],
        "sitelinks": entity.get("sitelinks", {}).get("enwiki") and None,
        "indian": is_indian(entity),
        "selection_source": source,
        "plot_heading": heading,
        "intro": intro,
        "intro_first_paragraph": intro.split("\n\n")[0].strip(),
        "plot": plot,
    }
    return record, None


def stage_fetch(client: WikimediaClient, out: Path) -> dict:
    sel = read_json(out / "selection.json", None)
    if not sel:
        raise SystemExit("run select first")
    if sel.get("version") != SELECTION_VERSION:
        raise SystemExit("selection.json uses an older selection method; use a new output folder")
    films_path = out / "films.jsonl"
    films = {f["qid"]: f for f in read_jsonl(films_path)}
    labels = read_json(out / "labels.json", {})
    checked: dict = sel["checked"]
    indian_kept: list = sel["indian_kept"]
    bucket_kept: dict = sel["indian_bucket_kept"]
    global_kept: list = sel["global_kept"]
    total = sel["total"]

    def save():
        write_jsonl(films_path, list(films.values()))
        write_json(out / "labels.json", labels)
        write_json(out / "selection.json", sel)

    def consider(c: dict, source: str) -> bool:
        """Whether a candidate still needs checking for this source."""
        if c["qid"] in indian_kept or c["qid"] in global_kept:
            return False
        status = checked.get(c["qid"])
        if status is None:
            return True
        # A film passed over only because it did not fit an Indian bucket can still enter
        # through the global list. Content skips (no plot and so on) stay skipped.
        return source == "global" and status.startswith("not an Indian")

    def fill(queue: list[dict], kept: list, target: int, source: str, bucket: str | None = None) -> None:
        i = 0
        pending: list[dict] = []
        mismatched: set[str] = set()
        while len(kept) < target:
            while len(pending) < 20 and i < len(queue):
                c = queue[i]
                i += 1
                if c["qid"] in mismatched:
                    continue
                if consider(c, source) and all(c["qid"] != x["qid"] for x in pending):
                    pending.append(c)
            if not pending:
                if i >= len(queue):
                    print(f"{source}{':' + bucket if bucket else ''}: candidates exhausted at {len(kept)}/{target}", flush=True)
                    return
                continue
            ids = [c["qid"] for c in pending]
            entities = fetch_entities(client, ids)
            wanted = []
            for c in pending:
                e = entities.get(c["qid"], {"missing": ""})
                if source == "indian" and bucket is not None and "missing" not in e:
                    actual = indian_bucket(e)
                    if actual is None:
                        checked[c["qid"]] = "not an Indian film (no Indian original language, or made outside India)"
                        continue
                    if actual != bucket:
                        # Count a multilingual film only in its own bucket, which comes later or earlier.
                        mismatched.add(c["qid"])
                        continue
                if source == "indian" and bucket is None and "missing" not in e and not is_indian(e):
                    checked[c["qid"]] = "not an Indian film (no Indian original language, or made outside India)"
                    continue
                wanted.append(c)
            pages = fetch_wikitext(client, [c["enwiki_title"] for c in wanted]) if wanted else {}
            need_labels: set[str] = set()
            for c in wanted:
                e = entities.get(c["qid"], {})
                need_labels.update(claim_ids(e, "P364"))
                need_labels.update(claim_ids(e, "P495"))
                need_labels.update(claim_ids(e, "P57"))
                need_labels.update(claim_ids(e, "P161")[:MAIN_CAST])
            fetch_labels(client, need_labels, labels)
            for c in wanted:
                if len(kept) >= target:
                    break
                e = entities.get(c["qid"], {"missing": ""})
                rec, reason = build_record(c["qid"], e, pages.get(c["enwiki_title"], {"missing": True}), labels, source)
                if rec is None:
                    checked[c["qid"]] = reason
                    continue
                rec["sitelinks"] = c["sitelinks"]
                rec["indian_bucket"] = indian_bucket(e) if is_indian(e) else None
                films[c["qid"]] = rec
                checked[c["qid"]] = "kept"
                kept.append(c["qid"])
                if source == "indian" and kept is not indian_kept:
                    indian_kept.append(c["qid"])
            done = {c["qid"] for c in pending if c["qid"] in checked}
            pending = [c for c in pending if c["qid"] not in done and c["qid"] not in mismatched]
            save()
            print(f"{source}{':' + bucket if bucket else ''}: kept {len(kept)}/{target}, checked {len(checked)}", flush=True)

    for bucket, target in sel["bucket_targets"].items():
        kept_here = bucket_kept[bucket]
        fill(sel["indian_buckets"][bucket], kept_here, target, "indian", bucket)
    # If some buckets ran dry, top up the Indian quota from the other buckets by sitelinks.
    if len(indian_kept) < sel["indian_quota"]:
        rest = []
        seen = set()
        for rows in sel["indian_buckets"].values():
            for c in rows:
                if c["qid"] not in seen:
                    seen.add(c["qid"])
                    rest.append(c)
        rest.sort(key=lambda r: (-r["sitelinks"], int(r["qid"][1:])))
        fill(rest, indian_kept, sel["indian_quota"], "indian", None)
    # Indian films already kept are not counted again in the global list.
    fill(sel["global"], global_kept, total - len(indian_kept), "global")
    save()
    return sel


# ---------------------------------------------------------------- chunks


def build_chunks(film: dict) -> list[dict]:
    year = str(film["year"]) if film.get("year") else "year unknown"
    head = [f"{film['title']} ({year})."]
    if film.get("alt_titles"):
        head.append("Also known as: " + ", ".join(film["alt_titles"][:5]) + ".")
    if film.get("directors"):
        head.append("Directed by " + ", ".join(film["directors"]) + ".")
    if film.get("cast"):
        head.append("Starring " + ", ".join(film["cast"]) + ".")
    if film.get("languages"):
        head.append("Language: " + ", ".join(film["languages"]) + ".")
    header = " ".join(head)
    prefix2 = f"{film['title']} ({year})."

    header_words = words(header)
    # The lead section of a film article runs to a median of about 350 words, which would fill
    # chunk 1 on its own. Use its first paragraph, which carries the premise, and give the
    # rest of the room to the plot.
    intro_words = words(film.get("intro_first_paragraph") or film["intro"].split("\n\n")[0])
    plot_words = words(film["plot"])
    body = intro_words + plot_words
    first_room = max(CHUNK_WORDS - len(header_words), 0)
    chunks = []
    first = header_words + body[:first_room]
    chunks.append(" ".join(first))
    rest = body[first_room:]
    if rest:
        prefix_words = words(prefix2)
        room = max(CHUNK_WORDS - len(prefix_words), 0)
        chunks.append(" ".join(prefix_words + rest[:room]))
        dropped = max(len(rest) - room, 0)
    else:
        dropped = 0
    out = []
    for n, text in enumerate(chunks, start=1):
        out.append(
            {
                "chunk_id": f"{film['qid']}#{n}",
                "qid": film["qid"],
                "chunk_index": n,
                "title": film["title"],
                "year": film.get("year"),
                "text": text,
                "words": len(words(text)),
                "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "wikipedia_revid": film.get("wikipedia_revid"),
                "wikidata_revid": film.get("wikidata_revid"),
                "dropped_words": dropped if n == len(chunks) else 0,
            }
        )
    return out


def stage_chunk(out: Path) -> list[dict]:
    films = read_jsonl(out / "films.jsonl")
    chunks = []
    for f in films:
        chunks.extend(build_chunks(f))
    write_jsonl(out / "chunks.jsonl", chunks)
    # One document per film for BM25: metadata plus intro and plot.
    docs = []
    for f in films:
        docs.append(
            {
                "id": f["qid"],
                "title": f["title"],
                "alt_titles": f["alt_titles"],
                "year": f["year"],
                "languages": f["languages"],
                "directors": f["directors"],
                "cast": f["cast"],
                "wikipedia_url": f["wikipedia_url"],
                "wikipedia_revid": f["wikipedia_revid"],
                "intro": f["intro"],
                "plot": f["plot"],
            }
        )
    write_jsonl(out / "documents.jsonl", docs)
    return chunks


# ---------------------------------------------------------------- embeddings


class EmbeddingNotConfigured(RuntimeError):
    pass


def cloudflare_embedder(texts: list[str]) -> list[list[float]]:
    """Hosted embeddings from Cloudflare Workers AI. Needs CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN."""
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        raise EmbeddingNotConfigured("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are not set")
    import urllib.request

    url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{EMBED_MODEL}"
    req = urllib.request.Request(
        url,
        data=json.dumps({"text": texts}).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["result"]["data"]


def stage_embed(out: Path, embedder=cloudflare_embedder, batch_size: int = 50, model: str = EMBED_MODEL) -> dict:
    chunks = read_jsonl(out / "chunks.jsonl")
    state_path = out / "embeddings_state.json"
    state = read_json(state_path, {"model": model, "dim": EMBED_DIM, "chunks": {}})
    if state.get("model") != model:
        state = {"model": model, "dim": EMBED_DIM, "chunks": {}}
    known = state["chunks"]
    todo = [c for c in chunks if known.get(c["chunk_id"], {}).get("content_hash") != c["content_hash"]]
    live = {c["chunk_id"] for c in chunks}
    removed = [k for k in known if k not in live]
    stats = {"chunks": len(chunks), "to_embed": len(todo), "unchanged": len(chunks) - len(todo), "removed": len(removed)}
    if not todo:
        for k in removed:
            known.pop(k)
        write_json(state_path, state)
        stats["status"] = "nothing to embed"
        return stats
    for k in removed:
        known.pop(k)
    try:
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            vectors = embedder([c["text"] for c in batch])
            if len(vectors) != len(batch):
                raise RuntimeError("embedder returned the wrong number of vectors")
            for c, v in zip(batch, vectors):
                known[c["chunk_id"]] = {"content_hash": c["content_hash"], "vector": v}
            state["updated"] = now()
            write_json(state_path, state)
    except EmbeddingNotConfigured as e:
        stats["status"] = f"skipped: {e}"
        return stats
    stats["status"] = "embedded"
    return stats


# ---------------------------------------------------------------- stats


def percentile(values: list[int], p: float) -> float:
    if not values:
        return 0
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(out: Path) -> dict:
    sel = read_json(out / "selection.json", {})
    films = read_jsonl(out / "films.jsonl")
    chunks = read_jsonl(out / "chunks.jsonl")
    checked = sel.get("checked", {})
    reasons = Counter(v for v in checked.values() if v != "kept")
    per_film = Counter(c["qid"] for c in chunks)
    cw = [c["words"] for c in chunks]
    plot_w = [len(words(f["plot"])) for f in films]
    intro_w = [len(words(f["intro"])) for f in films]
    lang_counter = Counter()
    for f in films:
        if f["indian"]:
            for l in f["languages"] or ["unknown"]:
                lang_counter[l] += 1
    stats = {
        "generated": now(),
        "targets": {"total": sel.get("total"), "indian_quota": sel.get("indian_quota")},
        "candidates_checked": len(checked),
        "films_kept": len(films),
        "films_kept_indian_quota": len(sel.get("indian_kept", [])),
        "films_kept_global": len(sel.get("global_kept", [])),
        "films_kept_marked_indian": sum(1 for f in films if f["indian"]),
        "indian_kept_by_language": dict(lang_counter.most_common()),
        "indian_quota_by_bucket": {k: len(v) for k, v in sel.get("indian_bucket_kept", {}).items()},
        "indian_bucket_targets": sel.get("bucket_targets", {}),
        "all_kept_indian_films_by_bucket": dict(
            Counter(f.get("indian_bucket") or "unknown" for f in films if f.get("indian")).most_common()
        ),
        "skipped": sum(reasons.values()),
        "skipped_by_reason": dict(reasons.most_common()),
        "chunks": len(chunks),
        "films_with_one_chunk": sum(1 for v in per_film.values() if v == 1),
        "films_with_two_chunks": sum(1 for v in per_film.values() if v == 2),
        "chunk_words": {
            "min": min(cw) if cw else 0,
            "median": percentile(cw, 0.5),
            "mean": round(sum(cw) / len(cw), 1) if cw else 0,
            "max": max(cw) if cw else 0,
        },
        "plot_words": {"min": min(plot_w) if plot_w else 0, "median": percentile(plot_w, 0.5), "max": max(plot_w) if plot_w else 0},
        "intro_words": {"min": min(intro_w) if intro_w else 0, "median": percentile(intro_w, 0.5), "max": max(intro_w) if intro_w else 0},
        "films_with_text_dropped_after_two_chunks": sum(1 for c in chunks if c.get("dropped_words")),
        "words_dropped_after_two_chunks": sum(c.get("dropped_words", 0) for c in chunks),
        "films_missing_year": sum(1 for f in films if not f.get("year")),
        "films_missing_cast": sum(1 for f in films if not f.get("cast")),
        "films_missing_director": sum(1 for f in films if not f.get("directors")),
    }
    write_json(out / "stats.json", stats)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["select", "fetch", "chunk", "embed", "stats", "all"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--total", type=int, default=TARGET_TOTAL)
    ap.add_argument("--indian-quota", type=int, default=INDIAN_QUOTA)
    ap.add_argument("--sample", type=int, default=0, help="scale the targets down to this many films, keeping the 1:5 Indian share")
    args = ap.parse_args()
    total, quota = args.total, args.indian_quota
    if args.sample:
        total = args.sample
        quota = round(args.sample * args.indian_quota / args.total)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = WikimediaClient()
    t0 = time.time()
    if args.stage in ("select", "all"):
        stage_select(client, out, total, quota)
    if args.stage in ("fetch", "all"):
        stage_fetch(client, out)
    if args.stage in ("chunk", "all"):
        stage_chunk(out)
    if args.stage in ("embed", "all"):
        print(json.dumps(stage_embed(out), indent=1))
    if args.stage in ("stats", "all"):
        print(json.dumps(summarize(out), indent=1, ensure_ascii=False))
    print(f"done in {time.time() - t0:.1f}s, {client.requests} Wikimedia requests", flush=True)


if __name__ == "__main__":
    main()
