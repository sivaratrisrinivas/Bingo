#!/usr/bin/env python3
"""M3: build the 120-trace judge validation set and the captain's offline labeling files.

Input: eval/m3/explanations/traces.jsonl (generated from DEV cases only).
Output:
  eval/m3/judge/validation_set.jsonl     the 120 selected traces, with the movie text shown
  eval/m3/judge/labeling/judge_labeling.html
  eval/m3/judge/labeling/judge_labeling.csv
  eval/m3/judge/labeling/trace_metadata.json   prompt variant and source per trace, not shown to the labeler

Selection (seeded): at most 2 traces per dev case, at most 3 traces per explained movie,
about 45 traces from the deliberately weakened prompt, and about 10 traces from unsupported
dev cases. The labeler does not see the prompt variant.
"""
from __future__ import annotations

import collections
import csv
import json
import os
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
DATA = Path(os.environ.get("BINGO_DATA", "/workspace/bingo-data/full"))
SEED = 20270102
TARGET = 120
WEAK_TARGET = 45
UNSUPPORTED_TARGET = 10


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def movie_text(doc, chunks):
    parts = [f"Title: {doc['title']}"]
    if doc.get("year"):
        parts.append(f"Year: {doc['year']}")
    if doc.get("languages"):
        parts.append("Language: " + ", ".join(doc["languages"]))
    if doc.get("directors"):
        parts.append("Director: " + ", ".join(doc["directors"]))
    if doc.get("cast"):
        parts.append("Cast: " + ", ".join(doc["cast"][:6]))
    body = " ".join(t for t in chunks.get(doc["id"], []) if t)
    words = body.split()
    if len(words) > 450:
        body = " ".join(words[:450]) + " ..."
    parts.append("Catalog text: " + body)
    return "\n".join(parts)


def main():
    traces = [t for t in load_jsonl(HERE.parent / "explanations" / "traces.jsonl") if t["parse_ok"] and t["split"] == "dev"]
    docs = {str(d["id"]): d for d in load_jsonl(DATA / "documents.jsonl")}
    chunks = collections.defaultdict(list)
    for ch in load_jsonl(DATA / "chunks.jsonl"):
        chunks[ch["qid"]].append(ch["text"])
    rng = random.Random(SEED)
    rng.shuffle(traces)
    per_case, per_movie = collections.Counter(), collections.Counter()
    chosen = []

    def take(pool, limit):
        n = 0
        for t in pool:
            if n >= limit or len(chosen) >= TARGET:
                break
            if per_case[t["case_id"]] >= 2 or per_movie[t["movie_id"]] >= 3 or t in chosen:
                continue
            chosen.append(t)
            per_case[t["case_id"]] += 1
            per_movie[t["movie_id"]] += 1
            n += 1

    take([t for t in traces if not t["answerable"]], UNSUPPORTED_TARGET)
    take([t for t in traces if t["prompt_variant"] == "weak" and t["answerable"]],
         WEAK_TARGET - sum(1 for t in chosen if t["prompt_variant"] == "weak"))
    take([t for t in traces if t["prompt_variant"] == "standard" and t["answerable"]], TARGET)
    take(traces, TARGET)
    rng.shuffle(chosen)
    out = []
    for i, t in enumerate(chosen, 1):
        out.append({
            "label_id": f"J{i:03d}",
            "trace_id": t["trace_id"],
            "case_id": t["case_id"],
            "query": t["query"],
            "movie_id": t["movie_id"],
            "movie_title": t["movie_title"],
            "movie_text": movie_text(docs[t["movie_id"]], chunks),
            "explanation": t["reason"],
        })
    with open(HERE / "validation_set.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {f"J{i:03d}": {"trace_id": t["trace_id"], "case_id": t["case_id"], "movie_id": t["movie_id"],
                          "prompt_variant": t["prompt_variant"], "deliberately_weakened": t["deliberately_weakened"],
                          "answerable_case": t["answerable"], "movie_rank": t["movie_rank"],
                          "generator_model": t["generator_model"]}
            for i, t in enumerate(chosen, 1)}
    lab = HERE / "labeling"
    lab.mkdir(exist_ok=True)
    (lab / "trace_metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    with open(lab / "judge_labeling.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label_id", "user_search", "movie_title", "movie_text", "explanation", "label_pass_or_fail", "note"])
        for r in out:
            w.writerow([r["label_id"], r["query"], r["movie_title"], r["movie_text"], r["explanation"], "", ""])
    (lab / "judge_labeling.html").write_text(render_html(out))
    summary = {"traces": len(out), "weak_prompt": sum(1 for t in chosen if t["prompt_variant"] == "weak"),
               "standard_prompt": sum(1 for t in chosen if t["prompt_variant"] == "standard"),
               "unsupported_cases": sum(1 for t in chosen if not t["answerable"]),
               "distinct_cases": len(per_case), "distinct_movies": len(per_movie),
               "rank_counts": dict(collections.Counter(t["movie_rank"] for t in chosen)), "seed": SEED}
    (HERE / "validation_set_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Bingo explanation labeling</title>
<style>
body{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1d1d1f;line-height:1.45}
.meta{color:#666;font-size:14px}.box{border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin:12px 0}
.lbl{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:#666;margin-bottom:4px}
.text{white-space:pre-wrap;max-height:320px;overflow:auto;background:#fafafa;padding:8px;border-radius:6px}
.expl{font-size:17px;background:#fff8e1;padding:10px;border-radius:6px}
button{font-size:16px;padding:8px 18px;margin-right:8px;border-radius:6px;border:1px solid #aaa;background:#fff;cursor:pointer}
button.sel-pass{background:#d7f5dd;border-color:#2e7d32}button.sel-fail{background:#fdd;border-color:#c62828}
textarea{width:100%;min-height:48px}kbd{background:#eee;border-radius:4px;padding:1px 5px}
</style></head><body>
<h1>Bingo explanation labeling</h1>
<p>Decide whether the explanation is <b>supported by the movie text</b>. Full rules are in INSTRUCTIONS.md.</p>
<p class="meta"><b>Pass</b> if every claim the explanation makes about the movie is in the movie text, or it only talks about the search.
<b>Fail</b> if it claims anything about the movie that the text does not support or that contradicts it, even if that claim is true in real life.</p>
<div class="meta" id="progress"></div>
<div id="card"></div>
<div><button id="pass">Pass (p)</button><button id="fail">Fail (f)</button><button id="prev">Previous</button><button id="next">Next</button>
<button id="dl">Download labels (CSV)</button></div>
<p class="meta">Shortcuts: <kbd>p</kbd> pass, <kbd>f</kbd> fail, <kbd>j</kbd> or right arrow next, <kbd>k</kbd> or left arrow previous. Labels save in this browser automatically.</p>
<script>
const ROWS = __DATA__;
const STORE = "bingo_judge_labels_v1";
let saved = JSON.parse(localStorage.getItem(STORE) || "{}");
let i = 0;
function esc(s){return String(s).replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));}
function render(){
  const r = ROWS[i]; const s = saved[r.label_id] || {};
  const done = ROWS.filter(x => saved[x.label_id] && saved[x.label_id].label).length;
  const np = ROWS.filter(x => saved[x.label_id] && saved[x.label_id].label === "Pass").length;
  document.getElementById("progress").textContent = (i+1) + " of " + ROWS.length + " | " + r.label_id + " | labeled " + done + " (Pass " + np + ", Fail " + (done-np) + ")";
  document.getElementById("card").innerHTML = '<div class="box"><div class="lbl">User search</div>' + esc(r.query) + '</div>'
   + '<div class="box"><div class="lbl">Movie text shown to the app (' + esc(r.movie_title) + ')</div><div class="text">' + esc(r.movie_text) + '</div></div>'
   + '<div class="box"><div class="lbl">Explanation</div><div class="expl">' + esc(r.explanation) + '</div></div>'
   + '<div class="box"><div class="lbl">Note (optional)</div><textarea id="note">' + esc(s.note || "") + '</textarea></div>';
  document.getElementById("pass").className = s.label === "Pass" ? "sel-pass" : "";
  document.getElementById("fail").className = s.label === "Fail" ? "sel-fail" : "";
  document.getElementById("note").addEventListener("input", e => { saved[r.label_id] = Object.assign({}, saved[r.label_id], {note: e.target.value}); store(); });
}
function store(){ localStorage.setItem(STORE, JSON.stringify(saved)); }
function label(v){ const r = ROWS[i]; saved[r.label_id] = Object.assign({}, saved[r.label_id], {label: v}); store(); if (i < ROWS.length-1) i++; render(); }
function go(d){ i = Math.min(ROWS.length-1, Math.max(0, i+d)); render(); }
document.getElementById("pass").onclick = () => label("Pass");
document.getElementById("fail").onclick = () => label("Fail");
document.getElementById("next").onclick = () => go(1);
document.getElementById("prev").onclick = () => go(-1);
document.getElementById("dl").onclick = () => {
  const q = s => '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"';
  let csv = "label_id,trace_id,label_pass_or_fail,note\n";
  for (const r of ROWS){ const s = saved[r.label_id] || {}; csv += [r.label_id, r.trace_id, s.label || "", s.note || ""].map(q).join(",") + "\n"; }
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"}));
  a.download = "judge_labels.csv"; a.click();
};
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "p") label("Pass"); else if (e.key === "f") label("Fail");
  else if (e.key === "j" || e.key === "ArrowRight") go(1); else if (e.key === "k" || e.key === "ArrowLeft") go(-1);
});
render();
</script></body></html>
"""


def render_html(rows):
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", data)


if __name__ == "__main__":
    main()
