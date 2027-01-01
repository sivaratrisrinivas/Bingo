"""Explanation context, markdown stripping, and prompt version."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

import explain


def test_context_uses_matched_chunk_and_plot_window():
    query = "a man wakes up in a hotel and has notes written on his body because he cannot make new memories"
    chunk1 = "Memento (2000). " + " ".join(["opening"] * 340)
    chunk2 = "Leonard has anterograde amnesia and cannot make new memories. He writes notes on his body and keeps photographs. " + " ".join(["later"] * 300)
    movie = {
        "title": "Memento",
        "intro": "short intro",
        "chunks": [
            {"chunk_index": 1, "text": chunk1},
            {"chunk_index": 2, "text": chunk2},
        ],
    }
    ctx = explain.explanation_context(query, movie)
    assert "anterograde amnesia" in ctx["matched_chunk"]
    assert "notes on his body" in ctx["matched_chunk"]
    words = ctx["plot"].split()
    assert 120 <= len(words) <= 200
    assert "memories" in ctx["plot"] or "notes" in ctx["plot"]


def test_context_falls_back_to_intro_when_chunks_missing():
    movie = {"title": "Memento", "intro": "A man with memory loss uses notes and tattoos."}
    ctx = explain.explanation_context("memory loss notes", movie)
    assert "memory loss" in ctx["matched_chunk"]
    assert "tattoos" in ctx["plot"]


def test_clean_strips_markdown_marks():
    assert explain._clean("The movie *Memento* uses _notes_.") == "The movie Memento uses notes."


def test_prompt_version_is_recorded():
    assert explain.PROMPT_VERSION == "explain-v2"
    assert explain.RECORDED_VERSION == "2027-01-02/explain-v2"
    assert "may not fit" in explain.SYSTEM
    assert "specific details" in explain.SYSTEM

def test_clean_keeps_literal_stars_and_hashes():
    assert explain._clean("M*A*S*H is the #1 choice.") == "M*A*S*H is the #1 choice."
    assert explain._clean("Thunderbolts* matches the memory.") == "Thunderbolts* matches the memory."
    assert explain._clean("The movie *Memento* uses **notes** and _tattoos_.") == "The movie Memento uses notes and tattoos."
    assert explain._clean("# Match\nMemento follows a man with memory loss.") == "Match Memento follows a man with memory loss."
