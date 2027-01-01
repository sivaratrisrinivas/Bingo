# Milestone 1, phase A

What is in this branch, and how to run it.

## Ingestion

`ingest/ingest.py` builds the catalog from Wikidata and English Wikipedia. It needs no keys.

```
python ingest/ingest.py all --sample 100 --out /workspace/bingo-data/sample100
python ingest/ingest.py all --out /workspace/bingo-data/full
```

- Selection: films that are an instance of film on Wikidata and have an English Wikipedia article, ordered by sitelink count. About 1,000 of the 5,000 slots are reserved for Indian films: country of origin India, with an Indian original language such as Hindi, Telugu, Tamil, Malayalam, Kannada or Bengali. Films that list India as a country but are in English or another non-Indian language, often co-productions, do not take a reserved slot. They can still enter through the global ranking.
- Fetch: Wikidata facts (title, alternate titles, year, languages, countries, director, first six cast members) in batches of 50, and Wikipedia wikitext in batches of 20. Requests send a descriptive User-Agent, wait between calls, and retry with backoff on 429 and 5xx.
- Skips: no English article, disambiguation page, no plot section, or a plot under 50 words.
- Stored per film: Wikidata and Wikipedia revision IDs, so a later run can tell what changed.
- Chunks: at most two per film, about 350 words each. Chunk 1 starts with title, year, alternate titles, director, cast and language, then the first paragraph of the Wikipedia intro, then the start of the plot. The first paragraph is used because the full intro has a median of about 350 words and would fill chunk 1 alone. Chunk 2 starts with title and year, then continues the plot. Each chunk has a SHA-256 content hash.
- Resume: selection, fetched films and checked candidates are saved under the output folder, so a rerun continues where it stopped.
- Embeddings: `embed` sends only chunks whose hash changed since the last embedding. The Cloudflare call needs `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`. Without them it reports that it skipped and changes nothing.

Output files stay out of git.

## Search function

`api/index.py` is the Python search package for Vercel. `api/requirements.txt` lists only `nltk`, for the Porter stemmer. It imports the tokenizer and BM25 scoring from `cli/lib/keyword_search.py` and RRF from `cli/lib/rrf.py`. The RRF functions moved from `cli/lib/hybrid_search.py` into `cli/lib/rrf.py` unchanged, and `hybrid_search.py` still exports them, so importing RRF no longer loads torch.

- BM25 drops zero-score padding.
- Hybrid search takes the top 50 BM25 results and the top 50 vector results and fuses them with RRF, k=60.
- If the query embedding fails, it returns BM25 results.
- `api/build_index.py` writes the BM25 index as gzip-compressed JSON.

The HTTP handler, Supabase pgvector lookup, caching and logging come in phase B.
