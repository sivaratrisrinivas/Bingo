import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ingest"))

import ingest

WIKITEXT = """{{Infobox film|name=Example}}
'''Example''' is a 2001 film directed by [[Jane Doe|Jane D. Doe]].<ref>cite</ref>

It stars [[John Roe]].

== Plot ==
<!-- note -->
A [[detective|detective story]] begins. {{sfn|a|b}}

=== Part two ===
The end of the story.

== Cast ==
* Jane
"""


def test_extract_intro_and_plot():
    intro, plot, heading = extract = ingest.extract_intro_plot(WIKITEXT)
    assert heading == "plot"
    assert "Example is a 2001 film directed by Jane D. Doe." in intro
    assert "Infobox" not in intro and "cite" not in intro
    assert "detective story begins" in plot
    assert "The end of the story." in plot
    assert "Jane" not in plot.split("\n")[-1] or "Cast" not in plot
    assert "sfn" not in plot
    assert extract


def film(**kw):
    base = {
        "qid": "Q1",
        "title": "Example",
        "year": 2001,
        "alt_titles": [],
        "directors": ["Jane Doe"],
        "cast": ["John Roe"],
        "languages": ["English"],
        "intro": "Example is a 2001 film. " + "intro " * 40,
        "plot": "plotword " * 900,
        "wikipedia_revid": 10,
        "wikidata_revid": 20,
    }
    base.update(kw)
    return base


def test_chunks_at_most_two_and_about_350_words():
    chunks = ingest.build_chunks(film())
    assert len(chunks) == 2
    assert all(c["words"] <= ingest.CHUNK_WORDS for c in chunks)
    assert chunks[0]["text"].startswith("Example (2001).")
    assert "Starring John Roe." in chunks[0]["text"]
    assert "Example is a 2001 film." in chunks[0]["text"]
    assert chunks[1]["text"].startswith("Example (2001).")
    assert chunks[0]["wikipedia_revid"] == 10


def test_short_film_gets_one_chunk():
    chunks = ingest.build_chunks(film(plot="short plot " * 30, intro="Example is a film."))
    assert len(chunks) == 1


def test_chunk_hash_changes_with_text():
    a = ingest.build_chunks(film())
    b = ingest.build_chunks(film(plot="different " * 900))
    assert a[0]["content_hash"] != b[0]["content_hash"] or a[1]["content_hash"] != b[1]["content_hash"]
    again = ingest.build_chunks(film())
    assert [c["content_hash"] for c in a] == [c["content_hash"] for c in again]


def test_embed_only_changed_hashes(tmp_path):
    chunks = ingest.build_chunks(film()) + ingest.build_chunks(film(qid="Q2"))
    ingest.write_jsonl(tmp_path / "chunks.jsonl", chunks)
    calls = []

    def fake(texts):
        calls.append(len(texts))
        return [[0.1, 0.2] for _ in texts]

    first = ingest.stage_embed(tmp_path, embedder=fake)
    assert first["to_embed"] == len(chunks)
    second = ingest.stage_embed(tmp_path, embedder=fake)
    assert second["to_embed"] == 0
    assert second["status"] == "nothing to embed"

    chunks[1]["text"] += " changed"
    import hashlib

    chunks[1]["content_hash"] = hashlib.sha256(chunks[1]["text"].encode()).hexdigest()
    ingest.write_jsonl(tmp_path / "chunks.jsonl", chunks)
    third = ingest.stage_embed(tmp_path, embedder=fake)
    assert third["to_embed"] == 1
    assert calls == [len(chunks), 1]


def test_indian_rule():
    def ent(langs, countries):
        def claims(ids):
            return [{"mainsnak": {"snaktype": "value", "datavalue": {"value": {"id": i}}}} for i in ids]

        return {"claims": {"P364": claims(langs), "P495": claims(countries)}}

    assert ingest.is_indian(ent(["Q1568"], ["Q668"]))  # Hindi film from India
    assert not ingest.is_indian(ent(["Q1860"], ["Q30", "Q668"]))  # English co-production
    assert not ingest.is_indian(ent(["Q1860", "Q1568"], ["Q145"]))  # British film partly in Hindi
