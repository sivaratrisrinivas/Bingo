# Day 1 checks

Checked on 30 December 2026 for milestone 1 of the Bingo upgrade. Three questions: which data we can serve in a public AI app, which model IDs are available today, and whether the free Cloudflare embedding allowance covers the catalog.

## 1. Data source

Decision: keep the plan. Use Wikidata structured data (CC0) for film facts and English Wikipedia article text (CC BY-SA 4.0) for the intro and plot. Show attribution in the app and link each result to its Wikipedia article.

| Source | What the terms say | Usable for a public AI app? |
|---|---|---|
| Wikidata | "All structured data ... is released into the public domain under Creative Commons Zero." [Wikidata:Licensing](https://www.wikidata.org/wiki/Wikidata:Licensing) | Yes. |
| English Wikipedia text | Text can be reused under CC BY-SA 4.0, which asks for attribution and share-alike on modified text. [Wikipedia:Reusing Wikipedia content](https://en.wikipedia.org/wiki/Wikipedia:Reusing_Wikipedia_content) | Yes, with attribution and a license notice. |
| OMDb | The home page says "All content licensed under CC BY-NC 4.0" ([omdbapi.com](https://www.omdbapi.com/)). The terms grant use "solely for personal, non-commercial purposes", forbid creating "an index of any Contributions unless authorized by us in writing", and forbid derivative works ([OMDb Terms of Use](https://www.omdbapi.com/legal.htm)). | No. Non-commercial only, and a search index is exactly what the terms restrict. |
| MovieLens | The README license says the data "may be used for any research purposes" and "may not use this information for any commercial or revenue-bearing purposes without first obtaining permission". GroupLens also says "We typically do not permit public redistribution." ([MovieLens latest small README](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html), [MovieLens datasets](https://grouplens.org/datasets/movielens/)) | No. Research use only, and it has ratings and tags, not plots. |
| IMDb non-commercial datasets | "Subsets of IMDb data are available for access to customers for personal and non-commercial use." ([IMDb Non-Commercial Datasets](https://developer.imdb.com/non-commercial-datasets/)) | No. Personal and non-commercial only, and it has no plot text. |
| TMDB | Already ruled out by the plan because its API terms restrict AI use. Not used. | No. |

## 2. Model IDs

Checked by calling the model list endpoints with the existing keys on 30 December 2026.

| Role | Pinned model ID | Evidence |
|---|---|---|
| Primary LLM | `openai/gpt-oss-20b` | Listed by `GET https://api.groq.com/openai/v1/models` as active, context window 131,072. |
| Fallback LLM | `claude-haiku-5-5` | Listed by `GET https://api.anthropic.com/v1/models` as "Claude Haiku 5.5", lifecycle active, not deprecated. |
| Embeddings | `@cf/baai/bge-m3` | Cloudflare model page, 1,024 dimension vectors, 60,000 token context. [bge-m3](https://developers.cloudflare.com/workers-ai/models/bge-m3/) |

`claude-haiku-4-5-20251001` is also still listed as active, so it is a second fallback option if Haiku 5.5 pricing turns out too high. Prices were not checked here.

## 3. Cloudflare Workers AI embedding quota

Sources:

- [Workers AI pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/): "Our free allocation allows anyone to use a total of 10,000 Neurons per day at no charge." Limits "reset daily at 00:00 UTC". `@cf/baai/bge-m3` costs "1075 neurons per M input tokens" (listed as $0.012 per M input tokens).
- [Workers AI limits](https://developers.cloudflare.com/workers-ai/platform/limits/): text embedding models are limited to 3,000 requests per minute.

Measured on the 100-film sample: 200 chunks, 109,942 bge-m3 tokens in total, counted with the bge-m3 tokenizer from the BAAI model repository, including special tokens. That is a mean of 549.7 tokens per chunk and 1.602 tokens per word.

Math for about 10,000 chunks (5,000 films, two chunks each):

- Estimated tokens: 10,000 x 549.7 = about 5.50 million tokens.
- Neurons: 5.50 x 1,075 = about 5,910 neurons.
- Share of one free day: 5,910 / 10,000 = about 59%.
- Neurons per chunk: 549.7 x 1,075 / 1,000,000 = about 0.59.
- Free tokens per day: 10,000 / 1,075 x 1,000,000 = about 9.30 million tokens, which is about 16,900 chunks of this size.

So the full catalog fits in one day of free quota, with room left for query embeddings and re-runs. Even if chunks were twice as long, it would take about two days. Query embeddings at search time are short, so they add little. This estimate assumes the full catalog has similar chunk lengths to the sample, which picked the most linked films. Cloudflare reports actual neuron use in its dashboard, so phase B should compare this estimate with the real number after the first embedding run.

No Cloudflare account or token exists yet, so no embedding call has been made.
