#!/usr/bin/env python3
"""Step 5 of the M2 eval set: build the captain review file.

Writes eval/m2/review/captain_review.csv (open in any spreadsheet) and
eval/m2/review/captain_review.html (a local page with keyboard shortcuts, no server needed).

Plan, Eval design section 2:
- dev: review every case, keep, edit or reject it, and add other movies that fit equally well.
- test: review every case flagged by the filters or by retrieval disagreement, plus a random
  sample. If the sample shows more than 10% bad labels, review the whole test split.

Flags used here:
- regenerated: the first generated query was rejected by a filter and rewritten.
- bm25_miss@5: BM25 did not put the proposed movie in the top 5.
- retriever_disagreement@5: BM25, semantic and hybrid differ on whether the proposed movie is in the top 5.
- retriever_disagreement@1: BM25 and semantic return different first films, and exactly one of them is the proposed movie.
- adversarial: sequel, prequel or remake case.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, HERE, WORK, load_jsonl

SEED = 20270102
TEST_SAMPLE = 30


def main() -> int:
    films = {f["qid"]: f for f in load_jsonl(DATA / "films.jsonl")}
    cases = load_jsonl(HERE / "dev.jsonl") + load_jsonl(HERE / "test.jsonl")
    traces = {}
    all_traces = {}
    for split in ("dev", "test"):
        for t in load_jsonl(WORK / f"traces_{split}.jsonl"):
            all_traces.setdefault(t["case_id"], {})[t["mode"]] = t
            if t["mode"] == "bm25":
                traces[t["case_id"]] = t

    def disagreement(c):
        """True when retrievers differ on whether the proposed film is in the top 5."""
        if not c["answerable"]:
            return False
        by_mode = all_traces.get(c["case_id"], {})
        hits = {
            t["rank_of_first_relevant"] is not None and t["rank_of_first_relevant"] <= 5
            for t in by_mode.values()
        }
        return len(hits) > 1

    def top1_disagreement(c):
        """True when BM25 and semantic return different first films and one of them is not the proposed film."""
        if not c["answerable"]:
            return False
        by_mode = all_traces.get(c["case_id"], {})
        if "bm25" not in by_mode or "semantic" not in by_mode:
            return False
        b = by_mode["bm25"]["ranked_ids"][:1]
        v = by_mode["semantic"]["ranked_ids"][:1]
        target = c["relevant_ids"][:1]
        return b != v and (b == target or v == target)

    flagged = set()
    for c in cases:
        if c["split"] != "test":
            continue
        t = traces.get(c["case_id"])
        # Cases rewritten after a filter rejection passed the filters afterwards, so they are
        # not flagged here; they stay eligible for the random sample.
        if not c["answerable"] or c.get("adversarial"):
            flagged.add(c["case_id"])
        elif disagreement(c) or top1_disagreement(c):
            flagged.add(c["case_id"])
        elif t and (t["rank_of_first_relevant"] is None or t["rank_of_first_relevant"] > 5):
            flagged.add(c["case_id"])
    pool = sorted(c["case_id"] for c in cases
                  if c["split"] == "test" and c["answerable"] and c["case_id"] not in flagged)
    sample = set(random.Random(SEED).sample(pool, min(TEST_SAMPLE, len(pool))))

    rows = []
    for c in cases:
        t = traces.get(c["case_id"])
        flags = []
        if c["answerable"] and (c.get("generation_round") or 1) > 1:
            flags.append("regenerated")
        if c.get("adversarial"):
            flags.append("adversarial")
        if c["answerable"] and t and (t["rank_of_first_relevant"] is None or t["rank_of_first_relevant"] > 5):
            flags.append("bm25_miss@5")
        if disagreement(c):
            flags.append("retriever_disagreement@5")
        elif top1_disagreement(c):
            flags.append("retriever_disagreement@1")
        if c["split"] == "dev":
            review = "yes: all dev cases"
        elif c["case_id"] in flagged:
            review = "yes: flagged"
        elif c["case_id"] in sample:
            review = "yes: random sample"
        else:
            review = "optional"
        target = c["relevant_ids"][0] if c["relevant_ids"] else None
        f = films.get(target, {})
        top = []
        if t:
            for i, qid in enumerate(t["ranked_ids"][:5], 1):
                m = films.get(qid, {})
                mark = "*" if qid == target else ""
                top.append(f"{i}. {m.get('title', qid)} ({m.get('year')}){mark}")
        related = [f"{films[r]['title']} ({films[r].get('year')})" for r in c.get("related_ids", []) if r in films]
        if t and c["answerable"]:
            rank = t["rank_of_first_relevant"] or "not in top 50"
        else:
            rank = ""
        other_top = {}
        for mode in ("semantic", "hybrid"):
            mt = all_traces.get(c["case_id"], {}).get(mode)
            shown = []
            if mt:
                for i, qid in enumerate(mt["ranked_ids"][:5], 1):
                    m = films.get(qid, {})
                    mark = "*" if qid == target else ""
                    shown.append(f"{i}. {m.get('title', qid)} ({m.get('year')}) [{qid}]{mark}")
            other_top[mode + "_top5"] = " | ".join(shown)
            if mt and c["answerable"]:
                other_top[mode + "_rank_of_proposed"] = mt["rank_of_first_relevant"] or "not in top 50"
            else:
                other_top[mode + "_rank_of_proposed"] = ""
        rows.append({
            "case_id": c["case_id"],
            "split": c["split"],
            "review": review,
            "query": c["query"],
            "answerable": "yes" if c["answerable"] else "no",
            "proposed_movie": f"{f.get('title')} ({f.get('year')})" if target else "",
            "proposed_id": target or "",
            "unsupported_kind": c.get("unsupported_kind", ""),
            "wikipedia": f.get("wikipedia_url", ""),
            "plot_excerpt": " ".join((f.get("plot") or "").split()[:120]),
            "related_films": "; ".join(related),
            "bm25_rank_of_proposed": rank,
            "bm25_top5": " | ".join(top),
            **other_top,
            "flags": ", ".join(flags),
            "clue": c.get("clue", ""),
            "memory_error": c.get("error", ""),
            "style": c.get("style", ""),
            "decision (keep/edit/reject)": "",
            "edited_query": "",
            "other_correct_movie_ids": "",
            "notes": "",
        })

    out_dir = HERE / "review"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "captain_review.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    page = HTML.replace("__DATA__", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/"))
    (out_dir / "captain_review.html").write_text(page, encoding="utf-8")

    counts: dict = {}
    for r in rows:
        counts[(r["split"], r["review"])] = counts.get((r["split"], r["review"]), 0) + 1
    for k, v in sorted(counts.items()):
        print(k, v)
    print("wrote", csv_path, "and", out_dir / "captain_review.html")
    return 0


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Bingo eval review</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
header{padding:10px 18px;background:#222;color:#fff;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
main{max-width:980px;margin:18px auto;padding:0 16px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px 18px;margin-bottom:12px}
.q{font-size:1.25em;margin:6px 0 12px}
.meta{color:#555;font-size:.92em}
.plot{white-space:pre-wrap;background:#fafaf7;padding:8px;border-radius:6px}
kbd{background:#eee;border:1px solid #ccc;border-radius:4px;padding:0 5px}
label{display:block;margin-top:8px;font-size:.92em}
input[type=text],textarea{width:100%;box-sizing:border-box;font:inherit;padding:6px}
button{font:inherit;padding:6px 12px;margin-right:6px;cursor:pointer}
.keep{background:#dff3df}.edit{background:#fff3cf}.reject{background:#f8dcdc}
.flag{color:#9a4b00}
</style></head><body>
<header><strong>Bingo eval review</strong><span id="progress"></span>
<label style="margin:0"><input type="checkbox" id="onlytodo" checked> only cases marked for review</label>
<button id="export">Download decisions (CSV)</button></header>
<main>
<p class="meta">Keys: <kbd>k</kbd> keep, <kbd>e</kbd> edit, <kbd>r</kbd> reject, <kbd>j</kbd> or <kbd>&rarr;</kbd> next, <kbd>&larr;</kbd> previous. Decisions stay in this browser until you download them.</p>
<div id="card" class="card"></div>
</main>
<script>
const DATA = __DATA__;
const KEY = "bingo-m2-review-v1";
let saved = JSON.parse(localStorage.getItem(KEY) || "{}");
let list = [], idx = 0;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function rebuild(){
  const only = document.getElementById("onlytodo").checked;
  list = DATA.filter(r => !only || r.review.startsWith("yes"));
  idx = Math.min(idx, Math.max(0, list.length - 1));
  render();
}
function decision(id){ return saved[id] || {}; }
function render(){
  const done = list.filter(r => decision(r.case_id).decision).length;
  document.getElementById("progress").textContent = (list.length ? idx + 1 : 0) + " / " + list.length + ", " + done + " decided";
  const r = list[idx];
  const el = document.getElementById("card");
  if(!r){ el.innerHTML = "No cases."; return; }
  const d = decision(r.case_id);
  let head = '<div class="meta">' + esc(r.case_id) + ' &middot; ' + esc(r.split) + ' &middot; ' + esc(r.review) + ' &middot; answerable: ' + esc(r.answerable) + (r.unsupported_kind ? ' &middot; ' + esc(r.unsupported_kind) : '') + ' <span class="flag">' + esc(r.flags) + '</span></div>';
  let movie;
  if(r.proposed_movie){
    movie = '<div><strong>Proposed movie:</strong> ' + esc(r.proposed_movie) + ' <span class="meta">' + esc(r.proposed_id) + '</span> ' + (r.wikipedia ? '<a href="' + esc(r.wikipedia) + '" target="_blank" rel="noopener">Wikipedia</a>' : '') + '</div>'
      + '<div class="meta">clue: ' + esc(r.clue) + ' &middot; memory error: ' + esc(r.memory_error) + ' &middot; style: ' + esc(r.style) + (r.related_films ? ' &middot; related films: ' + esc(r.related_films) : '') + '</div>'
      + '<details><summary>Plot excerpt</summary><div class="plot">' + esc(r.plot_excerpt) + '</div></details>';
  } else {
    movie = '<div><strong>Proposed answer:</strong> none, this case should have no correct film in the catalog.</div>';
  }
  el.innerHTML = head + '<div class="q">' + esc(r.query) + '</div>' + movie
   + '<div class="meta">BM25 rank of proposed: ' + esc(r.bm25_rank_of_proposed) + '</div>'
   + '<div class="meta">BM25 top 5 (* marks the proposed movie): ' + esc(r.bm25_top5) + '</div>'
   + '<div class=meta>Semantic rank of proposed: ' + esc(r.semantic_rank_of_proposed) + '</div>'
   + '<div class=meta>Semantic top 5: ' + esc(r.semantic_top5) + '</div>'
   + '<div class=meta>Hybrid rank of proposed: ' + esc(r.hybrid_rank_of_proposed) + '</div>'
   + '<div class=meta>Hybrid top 5: ' + esc(r.hybrid_top5) + '</div>'
   + '<p><button class="keep" onclick="decide(\'keep\')">Keep (k)</button><button class="edit" onclick="decide(\'edit\')">Edit (e)</button><button class="reject" onclick="decide(\'reject\')">Reject (r)</button> <strong>' + esc(d.decision || "not decided") + '</strong></p>'
   + '<label>Edited query (only if you chose edit)<input type="text" id="edited" value="' + esc(d.edited_query || "") + '"></label>'
   + '<label>Other movies that are also correct (Wikidata ids or titles, comma separated)<input type="text" id="others" value="' + esc(d.other_correct_movie_ids || "") + '"></label>'
   + '<label>Notes<textarea id="notes" rows="2">' + esc(d.notes || "") + '</textarea></label>';
  for (const [id, field] of [["edited","edited_query"],["others","other_correct_movie_ids"],["notes","notes"]]) {
    document.getElementById(id).addEventListener("change", ev => { saved[r.case_id] = Object.assign({}, saved[r.case_id] || {}, {[field]: ev.target.value}); localStorage.setItem(KEY, JSON.stringify(saved)); });
  }
}
function decide(v){ const r = list[idx]; if(!r) return; saved[r.case_id] = Object.assign({}, saved[r.case_id] || {}, {decision: v}); localStorage.setItem(KEY, JSON.stringify(saved)); if(idx < list.length - 1) idx++; render(); }
document.addEventListener("keydown", ev => {
  if(["INPUT","TEXTAREA"].includes(document.activeElement.tagName)) return;
  if(ev.key === "k") decide("keep");
  else if(ev.key === "e") decide("edit");
  else if(ev.key === "r") decide("reject");
  else if(ev.key === "j" || ev.key === "ArrowRight"){ if(idx < list.length - 1) idx++; render(); }
  else if(ev.key === "ArrowLeft"){ if(idx > 0) idx--; render(); }
});
document.getElementById("onlytodo").addEventListener("change", rebuild);
document.getElementById("export").addEventListener("click", () => {
  const cols = ["case_id","split","review","query","proposed_id","decision","edited_query","other_correct_movie_ids","notes"];
  const q = s => '"' + String(s ?? "").replace(/"/g, '""') + '"';
  const lines = [cols.join(",")].concat(DATA.map(r => { const d = decision(r.case_id); return cols.map(c => q(c in d ? d[c] : r[c])).join(","); }));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], {type: "text/csv"}));
  a.download = "captain_review_decisions.csv";
  a.click();
});
rebuild();
</script></body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
