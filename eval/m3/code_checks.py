#!/usr/bin/env python3
"""M3 code checks for the explanation step (plan, Eval design section 5; write-code-eval).

These check things code can decide without judgment:
- ids_in_catalog: every returned movie id exists in the catalog.
- no_duplicate_ids: no movie id appears twice in one response.
- reason_present: every returned movie has a non-empty reason.
- reason_length: every reason is at most MAX_WORDS words (the standard prompt asks for 35).
- response_schema: the parsed model reply is {"reasons": [{"id": str, "reason": str}, ...]}.

Groundedness (whether the reason's claims are supported by the movie text) needs judgment
and is left to the LLM judge in eval/m3/judge/.
"""
from __future__ import annotations

MAX_WORDS = 40


def check_response_schema(reply) -> tuple[bool, str]:
    if not isinstance(reply, dict) or not isinstance(reply.get("reasons"), list):
        return False, "reply is not an object with a reasons list"
    for i, r in enumerate(reply["reasons"]):
        if not isinstance(r, dict) or not isinstance(r.get("id"), str) or not isinstance(r.get("reason"), str):
            return False, f"reasons[{i}] must have string id and string reason"
    return True, "ok"


def check_ids_in_catalog(ids: list[str], catalog: set[str]) -> tuple[bool, str]:
    bad = [q for q in ids if q not in catalog]
    return (not bad), ("ok" if not bad else f"ids not in catalog: {bad}")


def check_no_duplicate_ids(ids: list[str]) -> tuple[bool, str]:
    dup = sorted({q for q in ids if ids.count(q) > 1})
    return (not dup), ("ok" if not dup else f"duplicate ids: {dup}")


def check_reason_present(reason: str) -> tuple[bool, str]:
    ok = bool(reason and reason.strip())
    return ok, ("ok" if ok else "reason is empty")


def check_reason_length(reason: str, max_words: int = MAX_WORDS) -> tuple[bool, str]:
    n = len(reason.split())
    return n <= max_words, ("ok" if n <= max_words else f"reason has {n} words, limit {max_words}")


def check_trace(trace: dict, catalog: set[str]) -> dict:
    reason = trace.get("reason", "")
    results = {
        "ids_in_catalog": check_ids_in_catalog([trace["movie_id"]], catalog),
        "reason_present": check_reason_present(reason),
        "reason_length": check_reason_length(reason),
    }
    return {k: {"pass": v[0], "detail": v[1]} for k, v in results.items()}
