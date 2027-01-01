# M4 ranking report

Date: 2 January 2027 (IST).

This is the M4 ranking change. Dev was used for every comparison fix. The frozen test split was run once, after the config was chosen, and nothing was tuned after that run.

## What shipped

Weighted reciprocal rank fusion is now the default search fusion.

- Flag: `BINGO_FUSION`. Default `weighted_rrf`. Set `BINGO_FUSION=equal_rrf` to get the old equal-weight fusion back.
- Semantic weight: `BINGO_SEMANTIC_WEIGHT`, default 0.1. BM25 weight stays 1.0. k stays 60.
- Fusion uses unrounded scores. The score stored on each result is rounded only for display.
- The API and the CLI use the same fusion choice.
- The cache context includes the fusion mode and, for weighted fusion, the semantic weight. Results cached under one mode are not served under the other.

No query rewrite, named-film demotion, or reranker was added to the app. None of them clearly beat weighted RRF on dev.

Also on this branch: when a Langfuse export fails, the log now includes the HTTP status and Langfuse's short error message. It does not log headers or keys.

`origin/main` was merged into `m4-ranking` (merge commit 9f5dd29, which includes 2a6ab03).

## Dev results

Answerable dev cases: 120. Comparison slice: 13 answerable cases labeled "comparison to another film".

Recomputed BM25 and semantic lists matched the saved dev traces on all 130 dev cases.

| Variant | Recall@5 | Recall@20 | Recall@50 | MRR@10 | Comparison hits@5 |
|---|---|---|---|---|---|
| BM25 | 0.8417 (101) | 0.9083 (109) | 0.9500 (114) | 0.7521 | 7/13 |
| Semantic | 0.6083 (73) | 0.7750 (93) | 0.8583 (103) | 0.4946 | 7/13 |
| Equal RRF (current hybrid) | 0.8417 (101) | 0.9417 (113) | 0.9583 (115) | 0.7355 | 8/13 |
| Weighted RRF, semantic weight 0.1 | 0.8833 (106) | 0.9083 (109) | 0.9500 (114) | 0.7723 | 7/13 |
| Weighted RRF, drop named reference film | 0.8833 (106) | 0.9083 (109) | 0.9583 (115) | 0.7820 | 7/13 |
| Weighted RRF, move named reference film to the end | 0.8833 (106) | 0.9083 (109) | 0.9583 (115) | 0.7820 | 7/13 |
| Equal RRF, drop named reference film | 0.8583 (103) | 0.9417 (113) | 0.9583 (115) | 0.7387 | 9/13 |
| Strip named reference title from the query, then weighted RRF | 0.8833 (106) | 0.9083 (109) | 0.9417 (113) | 0.7703 | 8/13 |
| Groq rewrite, then weighted RRF | 0.8917 (107) | 0.9083 (109) | 0.9417 (113) | 0.7835 | 8/13 |
| Groq rewrite plus drop named reference film | 0.8917 (107) | 0.9083 (109) | 0.9417 (113) | 0.7835 | 8/13 |
| Cloudflare reranker on comparison-cue queries | 0.8833 (106) | 0.9083 (109) | 0.9500 (114) | 0.7524 | 7/13 |
| Cloudflare reranker on every query | 0.8333 (100) | 0.9083 (109) | 0.9500 (114) | 0.6757 | 7/13 |

Paired bootstrap versus weighted RRF, 10,000 resamples, seed 20270102:

| Variant minus weighted RRF | Recall@5 diff | 95% CI | Improved | Worsened | MRR@10 diff | 95% CI |
|---|---|---|---|---|---|---|
| BM25 | -0.0417 | [-0.0833, -0.0083] | 0 | 5 | -0.0202 | [-0.0482, 0.0060] |
| Equal RRF | -0.0417 | [-0.0917, 0.0083] | 3 | 8 | -0.0368 | [-0.0716, -0.0031] |
| Drop named reference film | 0.0000 | [0.0000, 0.0000] | 0 | 0 | +0.0097 | [0.0000, 0.0250] |
| Strip named reference title | 0.0000 | [-0.0250, 0.0250] | 1 | 1 | -0.0020 | [-0.0125, 0.0049] |
| Groq rewrite | +0.0083 | [-0.0167, 0.0417] | 2 | 1 | +0.0112 | [-0.0069, 0.0338] |
| Groq rewrite plus drop named film | +0.0083 | [-0.0167, 0.0417] | 2 | 1 | +0.0112 | [-0.0069, 0.0338] |
| Reranker on comparison-cue queries | 0.0000 | [-0.0250, 0.0250] | 1 | 1 | -0.0200 | [-0.0467, 0.0019] |
| Reranker on every query | -0.0500 | [-0.1000, -0.0083] | 1 | 7 | -0.0966 | [-0.1571, -0.0385] |

### Comparison fixes

Query rewriting used Groq `openai/gpt-oss-20b` only. Anthropic was not used for the measured rewrites. Three earlier rewrites had fallen back to Anthropic after Groq rate limits. Those three were redone on Groq, and every saved rewrite used for scoring is from Groq.

The rewriter ran only on the 24 dev queries that contain a comparison cue. It changed 17 of them. On the comparison slice it moved J. Edgar from rank 9 to rank 1 and Red Dawn from rank 3 to rank 1, and it moved Color of Night, The Skin I Live In, and Limitless up without putting them in the top 5. It also dropped Oopiri from rank 2 to rank 79. Overall recall@5 rose by one case, from 106 to 107, and the interval includes zero. That is not a clear gain, and the call adds latency on every gated search.

Dropping or moving the named reference film did not change comparison hits@5 for weighted RRF. It stayed 7/13. MRR@10 rose by 0.0097, with the interval touching zero.

Stripping the named title from the query raised comparison hits from 7/13 to 8/13, but recall@5 stayed 106/120 and Oopiri fell from rank 2 to rank 85.

The hosted reranker was Cloudflare `@cf/baai/bge-reranker-base`, which is available on the existing Workers AI account. It reranked the top 20 weighted-RRF films. On comparison-cue queries it left recall@5 unchanged and lowered MRR@10. On every query it lowered recall@5 from 0.8833 to 0.8333.

Chosen config: weighted RRF, semantic weight 0.1, k=60, no rewrite, no demotion, no reranker.

### Latency and cost

Groq rewrite latency, successful calls only, n=24: p50 362.4 ms, mean 359.1 ms, min 233.6 ms, max 526.3 ms. Mean tokens: 239.5 prompt and 97.8 completion. These calls were on the Groq free tier. The daily token limit was hit during the run (200,000 tokens per day), so later calls waited and retried. No dollar charge was recorded. A production rewrite would also need a second query embedding when the text changes.

Cloudflare reranker latency, n=130: p50 259.25 ms, mean 294.7 ms. Comparison-cue queries, n=24: p50 256.75 ms. Mean usage was 2.2665 neurons per call.

Weighted RRF itself adds no model call.

## Final test run

Frozen test sha256: `021bf89388be60b8b174f42e71decae8b390806a5d5b5638941dea18b2ca76f6`.

The run used the saved official test traces. Equal RRF rebuilt from the saved candidate lists matched the saved hybrid ranking on all 130 test cases. Weighted RRF was fused from those same candidate lists with the app fusion code.

Answerable test cases: 120. Comparison slice: 13.

| System | Recall@5 | Recall@20 | Recall@50 | MRR@10 | Comparison hits@5 |
|---|---|---|---|---|---|
| BM25 | 0.8500 (102) | 0.8917 (107) | 0.9500 (114) | 0.7944 | 8/13 |
| Equal RRF hybrid | 0.7917 (95) | 0.9167 (110) | 0.9417 (113) | 0.6908 | 6/13 |
| Weighted RRF, chosen M4 config | 0.8583 (103) | 0.9083 (109) | 0.9500 (114) | 0.7883 | 8/13 |

Weighted RRF minus BM25: recall@5 +0.0083, 95% CI [0.0000, 0.0250], 1 improved, 0 worsened. MRR@10 -0.0061, 95% CI [-0.0459, 0.0328], 9 improved, 10 worsened.

Weighted RRF minus equal RRF: recall@5 +0.0667, 95% CI [0.0167, 0.1250], 10 improved, 2 worsened. MRR@10 +0.0975, 95% CI [0.0525, 0.1459], 28 improved, 6 worsened.

Test recall@5 by clue:

| Clue | n | BM25 | Equal RRF | Weighted RRF |
|---|---|---|---|---|
| actor or language | 19 | 18 | 19 | 19 |
| character relationship | 22 | 21 | 19 | 21 |
| comparison to another film | 13 | 8 | 6 | 8 |
| misremembered dialogue | 19 | 12 | 12 | 12 |
| one scene or image | 23 | 21 | 16 | 21 |
| plot gist | 24 | 22 | 23 | 22 |

## Live preview, not used for tuning

Two live top-1 misses were checked locally after the config was chosen. They are not test cases and were not used to change the config.

- "three engineering college friends one goes missing": equal RRF and weighted RRF both put Nanban first and 3 Idiots second.
- "warrior prince raised unaware of royal lineage giant waterfall": equal RRF puts Rudhramadevi first and Baahubali: The Beginning second. Weighted RRF puts Baahubali: The Beginning first.

## Not done

No pull request and no deploy. The public results page and README results update from the plan were not part of this change.
