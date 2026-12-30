#!/usr/bin/env python3
"""Build the compressed BM25 index for the search function from ingest documents.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from index import BM25Index


def build(documents: str | Path, output: str | Path) -> int:
    docs = []
    with open(documents, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                d["id"] = d.get("id") or d["qid"]
                docs.append(d)
    index = BM25Index.build(docs)
    index.to_json_gz(output)
    return len(docs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("documents", help="documents.jsonl written by ingest/ingest.py")
    ap.add_argument("output", help="output path, for example bm25_index.json.gz")
    args = ap.parse_args()
    n = build(args.documents, args.output)
    size = Path(args.output).stat().st_size
    print(f"indexed {n} films, wrote {args.output} ({size} bytes)")


if __name__ == "__main__":
    main()
