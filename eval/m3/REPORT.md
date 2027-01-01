# M3 report: error analysis and judge design

Date: 2027-01-02 (IST). Branch: m3-error-analysis, from origin/m2-evals at cc63964.

All retrieval analysis in this report uses the dev split only. The frozen test split was not opened, and its sha256 still matches eval/m2/frozen_test.json.

## Captain approval of the M2 eval set

The captain approved the eval set in his own words, relayed on 2027-01-02 at 01:49 IST: "i reviewed and they look fine". This was a whole-set approval, not per-case decisions. It covers all 130 dev cases, the 112 test cases required for review, and the 42 tuples in eval/m2/tuples.json. The record is in eval/m3/approval.json. The proposed labels stay as they were.

## Method

I followed evals-start, which routed to error-discovery for the traces, then write-code-eval and write-judge-prompt for the explanation checks, with validate-evaluator for the plan after labeling. error-discovery is written for a live session with a human reviewer. No live review session ran, so I did the open coding myself: I read every dev case whose target was not at rank 1 in at least one mode, plus the 10 unsupported dev cases. That is 88 of the 130 dev cases (78 answerable cases plus 10 unsupported). The open codes are in eval/m3/open_codes_dev.json and eval/m3/low_rank_codes_dev.json. They are agent notes, not captain labels.

The semantic rankings in the traces were reproduced exactly from the live chunk vectors read in a read-only transaction (130 of 130 dev cases match the saved top 50). The app's RRF was recomputed from the saved candidate lists and matches the saved hybrid traces for 130 of 130 dev cases.

## Baseline on dev (answerable, n=120)

| Mode | recall@5 | recall@20 | recall@50 | MRR@10 | rank 1 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.8417 (101) | 0.9083 (109) | 0.9500 (114) | 0.7521 | 82 |
| Semantic | 0.6083 (73) | 0.7750 (93) | 0.8583 (103) | 0.4946 | 49 |
| Hybrid | 0.8417 (101) | 0.9417 (113) | 0.9583 (115) | 0.7355 | 78 |

## Where each mode lands the target (answerable dev, n=120)

| Mode | rank 1 | rank 2 to 5 (low-rank hit) | rank 6 to 20 | rank 21 to 50 | not in top 50 |
|---|---:|---:|---:|---:|---:|
| BM25 | 82 | 19 | 8 | 5 | 6 |
| Semantic | 49 | 24 | 20 | 10 | 17 |
| Hybrid | 78 | 23 | 12 | 2 | 5 |

## Failure taxonomy

### Hybrid misses: target not in the top 5 (19 cases)

Using the plan's classes:

| Class | Count | Example cases |
|---|---:|---|
| First-pass miss: not in the top 50 of either retriever | 3 | Q17047831 Rana Vikrama, Q304030 Eat Pray Love, Q3067642 Zindagi Na Milegi Dobara |
| Fusion miss: a retriever had it in its top 50, the fused list lost it | 2 | Q1130310 The Skin I Live In (BM25 rank 45), Q47492499 Detective Pikachu (BM25 rank 37) |
| Ranking miss: in the fused candidates but not the top 5 | 14 | see below |
| Catalog gap or bad label | 0 | all 120 targets are in the catalog |

The 14 ranking misses split by cause:

| Cause | Count | Example cases |
|---|---:|---|
| Semantic did not find the target in its top 50 and pushed a BM25 top-5 hit down | 7 | Q112030632 Varisu, Q112083510 Pushpa 2, Q112977213 Mickey 17, Q465979 Shadow of a Doubt, Q4766866 Anna Bond, Q553920 Red Dawn, Q7654086 Swayamvaram |
| Semantic found the target in its top 5 but BM25 did not, and fusion left it outside the top 5 | 4 | Q1286387 The Cat in the Hat, Q466514 The Duchess, Q633571 Fearless, Q753517 Limitless |
| Both retrievers weak | 3 | Q221305 Star Trek III, Q30612603 Mersal, Q626101 Days and Nights in the Forest |

### Hybrid low-rank hits: target at rank 2 to 5 (23 cases)

| Cause | Count | Example cases |
|---|---:|---|
| A similar film or shared theme is ranked above the target | 15 | Q108970067 12th Man, Q110351136 Yashoda, Q45394 The Cabin in the Woods, Q935945 Child's Play |
| A film named in the query, or the compared film, is ranked above the target | 3 | Q1111228 Color of Night, Q19899083 Oopiri, Q649165 Being John Malkovich |
| A sequel, remake or franchise neighbour is ranked above the target | 3 | Q171711 Star Trek Into Darkness, Q31202708 Top Gun: Maverick, Q8050748 Ye Maaya Chesave |
| A film sharing a word with the query is ranked above the target | 2 | Q1137236 J. Edgar, Q639611 Mahapurush |

### BM25 misses: target not in the top 5 (19 cases)

| Cause | Count | Example cases |
|---|---:|---|
| A film named in a comparison pulls the results | 6 | Q1111228, Q1130310, Q17047831, Q466514, Q633571, Q753517 |
| Ranking miss inside the top 20 for other reasons | 6 | Q1137236, Q15401703, Q2151097, Q649165, Q639611, Q99900595 |
| Misspelling breaks the keyword match | 2 | Q1286387 ("kat"), Q304030 ("gelatoo") |
| Dialogue or thin clue | 2 | Q30612603 Mersal, Q3067642 Zindagi Na Milegi Dobara |
| Wrong year, country or actor | 2 | Q221305, Q47492499 |
| Broad metadata query that many films fit | 1 | Q626101 |

### Semantic misses: target not in the top 5 (47 cases)

| Cause | Count | Example cases |
|---|---:|---|
| Short or generic clues lose to loose theme matches | 12 | Q108970067, Q112030632, Q2561440, Q949228 |
| Dialogue or quoted line not matched | 12 | Q261923 Get Shorty, Q204191 It's a Wonderful Life, Q7654086 Swayamvaram |
| A film named in a comparison pulls the results | 8 | Q1130310, Q553920, Q55815650 Charlie's Angels, Q649165 |
| Literal word or spelling pull (for example "surrogate" to Surrogates, "Duplentcy" to Duplex) | 5 | Q110351136, Q115931717, Q152456, Q304030, Q935945 |
| Names or specific details not picked up | 5 | Q112977213, Q27957908, Q27959455 Roma, Q5006132, Q5657943 |
| Wrong actor, year or country in the query | 4 | Q112083510, Q221305, Q2513681, Q47492499 |
| Broad metadata query that many films fit | 1 | Q626101 |

### Unsupported dev cases (10)

The app has no "not sure" answer, so all 10 unsupported dev cases still return five films. Examples: unsupported-01 (a TV series) returns El Camino first, and unsupported-06 (nonsense) returns The Purple Rose of Cairo first under BM25.

### Explanation errors

The app has no explanation step yet, so there are no production explanation traces. I generated stand-in explanation traces from dev cases (see the judge section). Reading a sample of 30 of the 120 labeling traces, the common problems were claims from outside knowledge (directors, awards, sequels, source novels, "star-making turn"), which came mostly from the deliberately weakened prompt, and confident match claims for films that share only a word with the search. These are observations for the judge design, not labels.

## Why semantic is weak

Dev recall@5 by slice, hits out of cases:

| Slice | BM25 | Semantic | Hybrid |
|---|---:|---:|---:|
| clue: misremembered dialogue | 16/19 | 6/19 | 14/19 |
| clue: comparison to another film | 7/13 | 7/13 | 8/13 |
| clue: plot gist | 20/24 | 14/24 | 21/24 |
| style: very short fragments | 26/31 | 12/31 | 26/31 |
| style: long personal story | 28/28 | 20/28 | 27/28 |
| popularity: popular | 34/44 | 19/44 | 35/44 |
| region: indian | 53/60 | 34/60 | 52/60 |
| query length 6 words or fewer | 14/14 | 6/14 | 13/14 |

Findings:

1. Chunk choice is a small part of the problem. Each film has up to two chunks of up to 350 words: chunk 1 is title, year, cast and the start of the article, chunk 2 is the rest of the plot. A film scores its best chunk. Using chunk 1 only gives semantic recall@5 0.6417 (77/120) against 0.6083 (73/120) for the current best-chunk rule. Using the plot chunk instead gives 0.3583 (43/120). The mean of both chunks gives 0.6417 (77/120) but recall@50 0.8167 (98/120). So the best-chunk rule lets the plot chunk win sometimes and costs about 4 hits, but it does not explain most of the gap to BM25.
2. The bigger cause is the queries. Semantic does worst on very short fragments (12/31), queries of 6 words or fewer (6/14), and misremembered dialogue (6/19). These queries are lists of distinctive words, which BM25 handles well. Semantic also matches on loose themes and on single words, for example "surrogate mother fights killers hospital" returns Surrogates first.
3. Comparisons to another film hurt both retrievers, and semantic more often puts the named film first. On the 13 dev comparison cases, the named film is rank 1 for semantic in 5 cases, for BM25 in 3, and for hybrid in 3.

## Why hybrid does not beat BM25 at the top 5 on dev

On dev, hybrid and BM25 both get 101 of 120 in the top 5. Hybrid loses 7 BM25 top-5 hits and gains 7 others. Hybrid MRR@10 is lower (0.7355 against 0.7521), and hybrid puts the target at rank 1 in 78 cases against 82 for BM25. Within the top 10, hybrid ranks the target worse than BM25 in 20 cases and better in 20 cases.

The 7 losses are all cases where semantic did not have the target in its top 50: Varisu, Pushpa 2, Mickey 17, Shadow of a Doubt, Anna Bond, Red Dawn and Swayamvaram. With equal weights, semantic-only candidates enter the fused top 5 and push the BM25 hit down. Across the 120 answerable dev cases, 215 of the 600 hybrid top-5 slots are films outside the BM25 top 10.

RRF uses ranks only, so score normalization is not involved in the current fusion. The RRF code does round fused scores to 3 decimals, which creates ties: 478 top-10 slots across the 130 dev cases share a rounded score with another top-10 film, and removing the rounding changes the top-5 set in 31 of 130 dev cases. The effect on metrics is tiny: unrounded equal-weight RRF has recall@5 0.8417 (101) and MRR@10 0.7322, against 0.7355 for the app.

## Dev experiments

All numbers are dev, answerable, n=120. Nothing here was run on test.

### Semantic weight in RRF (BM25 weight 1, k=60, unrounded)

| Semantic weight | recall@5 | recall@20 | recall@50 | MRR@10 |
|---:|---:|---:|---:|---:|
| 0 (BM25 only) | 0.8417 (101) | 0.9083 (109) | 0.9500 (114) | 0.7521 |
| 0.05 | 0.8583 (103) | 0.9083 (109) | 0.9500 (114) | 0.7685 |
| 0.1 | 0.8833 (106) | 0.9083 (109) | 0.9500 (114) | 0.7723 |
| 0.15 | 0.8667 (104) | 0.9083 (109) | 0.9500 (114) | 0.7652 |
| 0.2 | 0.8750 (105) | 0.9167 (110) | 0.9500 (114) | 0.7591 |
| 0.3 | 0.8583 (103) | 0.9250 (111) | 0.9500 (114) | 0.7514 |
| 0.5 | 0.8333 (100) | 0.9167 (110) | 0.9500 (114) | 0.7519 |
| 1.0 (unrounded current) | 0.8417 (101) | 0.9417 (113) | 0.9583 (115) | 0.7322 |

### RRF k, equal weights

| k | recall@5 | MRR@10 |
|---:|---:|---:|
| 0 | 0.8667 (104) | 0.7611 |
| 1 | 0.8667 (104) | 0.7644 |
| 5 | 0.8583 (103) | 0.7521 |
| 10 | 0.8833 (106) | 0.7486 |
| 20 | 0.8583 (103) | 0.7365 |
| 30 | 0.8500 (102) | 0.7341 |
| 60 (current) | 0.8417 (101) | 0.7322 |
| 100 | 0.8417 (101) | 0.7189 |

### Candidate depth, equal weights, k=60

| Depth per retriever | recall@5 | recall@20 | MRR@10 |
|---:|---:|---:|---:|
| 5 | 0.8750 (105) | 0.9083 (109) | 0.7547 |
| 10 | 0.8667 (104) | 0.9417 (113) | 0.7371 |
| 20 | 0.8750 (105) | 0.9417 (113) | 0.7254 |
| 30 | 0.8583 (103) | 0.9417 (113) | 0.7268 |
| 50 (current) | 0.8417 (101) | 0.9417 (113) | 0.7322 |

### Score fusion (convex combination of normalized scores)

| Setting | recall@5 | recall@20 | MRR@10 |
|---|---:|---:|---:|
| min-max, alpha 0.5 | 0.8667 (104) | 0.9417 (113) | 0.7802 |
| min-max, alpha 0.6 | 0.8833 (106) | 0.9333 (112) | 0.7785 |
| min-max, alpha 0.7 | 0.8667 (104) | 0.9333 (112) | 0.7784 |
| z-score, alpha 0.7 | 0.8750 (105) | 0.9333 (112) | 0.7729 |
| z-score, alpha 0.8 | 0.8500 (102) | 0.9333 (112) | 0.7842 |
| max-normalization, alpha 0.7 | 0.8500 (102) | 0.9333 (112) | 0.7619 |
| min-max, chunk 1 semantic, alpha 0.7 | 0.8750 (105) | 0.9333 (112) | 0.7907 |

alpha is the BM25 share.

### Chunk 1 only semantic inside weighted RRF

| Semantic weight | recall@5 | recall@20 | MRR@10 |
|---:|---:|---:|---:|
| 0.1 | 0.8833 (106) | 0.9083 (109) | 0.7772 |
| 0.2 | 0.8750 (105) | 0.9167 (110) | 0.7707 |
| 1.0 | 0.8500 (102) | 0.9500 (114) | 0.7486 |

### Synopsis re-embedding

I embedded one synopsis per film for all 5,000 films: title, year, languages, up to 5 cast names, and the plot (or the intro if there is no plot), cut to 220 words. The same cached dev query vectors were used.

| System | recall@5 | recall@20 | recall@50 | MRR@10 |
|---|---:|---:|---:|---:|
| Synopsis semantic alone | 0.6583 (79) | 0.8333 (100) | 0.9000 (108) | 0.5465 |
| BM25 + synopsis, semantic weight 0.2 | 0.8833 (106) | 0.9250 (111) | 0.9500 (114) | 0.7755 |
| BM25 + synopsis, semantic weight 0.3 | 0.8833 (106) | 0.9417 (113) | 0.9500 (114) | 0.7815 |
| BM25 + synopsis, equal weights | 0.8583 (103) | 0.9667 (116) | 0.9750 (117) | 0.7619 |

Synopsis semantic helps short fragments (17/31 against 12/31) and plot gist (18/24 against 14/24), but not comparisons (7/13, unchanged).

### Fallback rules

Using BM25 alone when its top score is at least 1.5 times its second score, and weighted RRF with semantic weight 0.1 otherwise, gives recall@5 0.8833 (106) and MRR@10 0.7765, the same recall@5 as weighted RRF alone. BM25 returned at least 10 candidates for every answerable dev case, so a fallback based on too few BM25 candidates never triggers.

### Paired bootstrap on dev (10,000 resamples)

| Comparison | Metric | Difference | 95% interval | Cases improved | Cases worsened |
|---|---|---:|---|---:|---:|
| weighted RRF 0.1 minus BM25 | recall@5 | +0.0417 | [+0.0083, +0.0833] | 5 | 0 |
| weighted RRF 0.1 minus BM25 | MRR@10 | +0.0202 | [-0.0060, +0.0482] | 14 | 8 |
| weighted RRF 0.1 minus hybrid | recall@5 | +0.0417 | [-0.0083, +0.0917] | 8 | 3 |
| weighted RRF 0.1 minus hybrid | MRR@10 | +0.0368 | [+0.0031, +0.0716] | 22 | 12 |
| hybrid minus BM25 | recall@5 | 0.0000 | [-0.0583, +0.0583] | 7 | 7 |
| hybrid minus BM25 | MRR@10 | -0.0166 | [-0.0646, +0.0321] | 20 | 20 |

By clue, recall@5 hits for weighted RRF 0.1 against BM25 and hybrid: comparison to another film 7/13 against 7/13 and 8/13; misremembered dialogue 16/19 against 16/19 and 14/19; plot gist 22/24 against 20/24 and 21/24. The comparison slice stays the weakest, and the lower semantic weight drops some of the comparison cases that equal-weight hybrid rescued, for example Color of Night moves from hybrid rank 4 to rank 27 and J. Edgar from rank 2 to rank 9.

These are dev results after looking at several settings, so they are optimistic. The test split stays frozen for the chosen M4 version.

## Recommended M4 fix

1. First, ship BM25-weighted RRF with semantic weight 0.1 (k=60, no score rounding) behind a config flag. It is the cheapest change, needs no new model calls, and on dev it moves recall@5 from 101 to 106 of 120 and MRR@10 from 0.7355 to 0.7723. It lowers recall@20 from 113 to 109, the BM25 level.
2. Then test the plan's M4 options on dev against that setting: query rewriting, which can drop or downweight the film named in a comparison and fix misspellings, and hosted reranking. Comparison queries are the weakest slice and weighting does not fix them.
3. Synopsis vectors are optional. With semantic weight 0.3 they match 106 of 120 and keep recall@20 at 113, but they need a re-embedding of the catalog and did not beat weighted RRF on recall@5.

## Judge design

Failure mode: unsupported explanation, the plan's likely candidate. There are no production explanation traces yet, so this choice should be rechecked once the explanation step exists.

Code checks come first (eval/m3/code_checks.py): ids in catalog, no duplicate ids, reason present, reason length (limit 40 words), and response schema. On the 390 generated traces (130 dev cases, 3 candidates each): all ids are in the catalog, 0 of 130 responses have duplicate ids, all reasons are present, and the length check fails 3 of 261 standard-prompt reasons and 119 of 129 weak-prompt reasons. The weak prompt did not ask for a length limit.

The judge (eval/m3/judge/judge_prompt_v0.md) is binary. Pass: every claim about the movie is supported by the catalog text, or the explanation only talks about the search. Fail: at least one claim about the movie is not supported by the text or contradicts it, even if true in real life. The judge gets only the user search, the movie text and the explanation, and returns a critique before the verdict. The draft has 4 illustration examples, which must be replaced by examples from the training split of the captain's labels. The judge model should be a pinned Anthropic model, since the explanations were written by Claude Haiku and Groq.

Validation set: 120 traces from dev cases only, in eval/m3/judge/validation_set.jsonl. It has 75 traces from the standard prompt and 45 from the deliberately weakened prompt, 10 traces from unsupported dev cases, 87 distinct cases and 118 distinct movies. After labeling, split by movie into about 18 train, 52 dev and 50 test, then follow validate-evaluator: iterate on dev until TPR and TNR are both above 90% (minimum 80%), and run the test split once. No judge accuracy is claimed, because there are no labels yet.

## What the captain needs to do for the 120 labels

1. Open https://github.com/sivaratrisrinivas/Bingo/tree/m3-error-analysis/eval/m3/judge/labeling and download judge_labeling.html and INSTRUCTIONS.md.
2. Open judge_labeling.html in a browser. It works offline.
3. For each of the 120 items, read the user search, the movie text and the explanation, and press p for Pass or f for Fail. Use the note box when unsure.
4. Click "Download labels (CSV)" and send back judge_labels.csv.

judge_labeling.csv is the spreadsheet alternative.

## Usage

- Explanation generation: Anthropic claude-haiku-5-5, 130 calls, 462,964 input tokens and 118,992 output tokens. Groq openai/gpt-oss-20b was rate limited and answered 1 call, 1,658 input and 174 output tokens.
- Cloudflare Workers AI bge-m3: about 1,574 neurons estimated from word counts for the 5,000 synopsis embeddings. Dev query vectors came from the M2 cache, so no query embeddings were called.
- Database: read-only reads of chunk vectors only.
