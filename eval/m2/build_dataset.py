#!/usr/bin/env python3
"""Step 4 of the M2 eval set: write the dev and test splits and freeze the test split.

Inputs: WORK/assignments.jsonl, WORK/generated.jsonl, WORK/filter_status.json, unsupported.py.
Outputs:
  eval/m2/dev.jsonl          answerable dev cases plus 10 unsupported dev cases
  eval/m2/test.jsonl         answerable test cases plus 10 unsupported test cases (frozen)
  eval/m2/frozen_test.json   sha256 of test.jsonl and the counts, written once
  eval/m2/dataset_summary.json

The split is by movie and was fixed in step 1, before any query was generated.
If test.jsonl already exists and differs from what would be written, the script stops,
unless --refreeze is given. Only refreeze before anyone has looked at test results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, HERE, WORK, load_jsonl
from unsupported import UNSUPPORTED

DATASET_VERSION = "m2-v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refreeze", action="store_true")
    args = ap.parse_args()

    films = {f["qid"]: f for f in load_jsonl(DATA / "films.jsonl")}
    assignments = load_jsonl(WORK / "assignments.jsonl")
    status = json.loads((WORK / "filter_status.json").read_text())
    rejected = [q for q, s in status.items() if not s["accepted"]]
    if rejected:
        print(f"{len(rejected)} cases are still rejected by the filters: {rejected}")
        return 1

    splits: dict[str, list[dict]] = {"dev": [], "test": []}
    for a in assignments:
        f = films[a["qid"]]
        s = status[a["qid"]]
        splits[a["split"]].append({
            "case_id": f"m2-{a['split']}-{a['qid']}",
            "split": a["split"],
            "answerable": True,
            "query": s["query"],
            "relevant_ids": [a["qid"]],
            "target_title": f["title"],
            "target_year": f.get("year"),
            "adversarial": a["adversarial"],
            "related_ids": [r["qid"] for r in a["related"]],
            "region": a["region"],
            "popularity": a["popularity"],
            "language": a["language"],
            "indian_bucket": a.get("indian_bucket"),
            "tuple_id": a["tuple_id"],
            "clue": a["clue"],
            "error": a["error"],
            "style": a["style"],
            "generation_round": s["round"],
            "realism": s["realism"],
            "source": "synthetic",
            "label_status": "proposed: source movie, not yet reviewed by the captain",
            "dataset_version": DATASET_VERSION,
        })
    counters = Counter()
    for split, kind, query in UNSUPPORTED:
        counters[split] += 1
        splits[split].append({
            "case_id": f"m2-{split}-unsupported-{counters[split]:02d}",
            "split": split,
            "answerable": False,
            "query": query,
            "relevant_ids": [],
            "unsupported_kind": kind,
            "source": "handwritten",
            "label_status": "proposed: no correct film in the catalog, not yet reviewed by the captain",
            "dataset_version": DATASET_VERSION,
        })

    for split, rows in splits.items():
        rows.sort(key=lambda r: (not r["answerable"], r["case_id"]))
        ids = [r["relevant_ids"][0] for r in rows if r["answerable"]]
        assert len(ids) == len(set(ids)), "a movie appears twice"
    dev_movies = {r["relevant_ids"][0] for r in splits["dev"] if r["answerable"]}
    test_movies = {r["relevant_ids"][0] for r in splits["test"] if r["answerable"]}
    assert not dev_movies & test_movies, "movie in both splits"

    dev_path, test_path, frozen_path = HERE / "dev.jsonl", HERE / "test.jsonl", HERE / "frozen_test.json"
    new_test = dump(splits["test"])
    if frozen_path.exists() and not args.refreeze:
        old = test_path.read_text(encoding="utf-8") if test_path.exists() else ""
        if old != new_test:
            print("test.jsonl is frozen and the new content differs. Refusing to overwrite.")
            return 1
    dev_path.write_text(dump(splits["dev"]), encoding="utf-8")
    test_path.write_text(new_test, encoding="utf-8")

    summary = {"dataset_version": DATASET_VERSION}
    for split, rows in splits.items():
        ans = [r for r in rows if r["answerable"]]
        summary[split] = {
            "total": len(rows),
            "answerable": len(ans),
            "unsupported": len(rows) - len(ans),
            "adversarial": sum(r["adversarial"] for r in ans),
            "region": dict(Counter(r["region"] for r in ans)),
            "popularity": dict(Counter(r["popularity"] for r in ans)),
            "clue": dict(Counter(r["clue"] for r in ans)),
            "error": dict(Counter(r["error"] for r in ans)),
            "style": dict(Counter(r["style"] for r in ans)),
            "indian_bucket": dict(Counter(r["indian_bucket"] for r in ans if r["region"] == "indian")),
            "generation_round": dict(Counter(str(r["generation_round"]) for r in ans)),
            "realism": dict(Counter(str(r["realism"]) for r in ans)),
            "unsupported_kinds": dict(Counter(r["unsupported_kind"] for r in rows if not r["answerable"])),
        }
    (HERE / "dataset_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")

    if not frozen_path.exists() or args.refreeze:
        frozen_path.write_text(json.dumps({
            "file": "eval/m2/test.jsonl",
            "sha256": sha256(test_path),
            "dataset_version": DATASET_VERSION,
            "cases": len(splits["test"]),
            "note": "Frozen test split. Do not tune on it. Run it once for the chosen final version.",
        }, indent=1) + "\n")
    frozen = json.loads(frozen_path.read_text())
    if frozen["sha256"] != sha256(test_path):
        print("frozen test hash mismatch")
        return 1
    for split in ("dev", "test"):
        s = summary[split]
        print(f"{split}: {s['total']} cases, {s['answerable']} answerable, {s['unsupported']} unsupported, "
              f"{s['adversarial']} adversarial")
    print("test sha256", frozen["sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
