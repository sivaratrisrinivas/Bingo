#!/usr/bin/env python3
"""Build the compressed BM25 index for the search function from ingest documents.jsonl."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from index import BM25Index


def encode_wikipedia_url(url: str) -> str:
    """Encode a stored article URL that was created before ingestion encoded titles."""
    prefix = "https://en.wikipedia.org/wiki/"
    if not url.startswith(prefix):
        return url
    rest = url[len(prefix):].replace(" ", "_").replace("?", "%3F").replace("#", "%23")
    rest = re.sub(r"%(?![0-9A-Fa-f]{2})", "%25", rest)
    return prefix + rest


def build(documents: str | Path, output: str | Path) -> int:
    docs = []
    with open(documents, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                d["id"] = d.get("id") or d["qid"]
                if d.get("wikipedia_url"):
                    d["wikipedia_url"] = encode_wikipedia_url(d["wikipedia_url"])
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
