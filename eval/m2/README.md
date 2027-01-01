# M2 eval set

Synthetic searches for films people half remember, built for the M2 baseline evals.
The catalog is the 5,000 film Wikidata and Wikipedia set in `/workspace/bingo-data/full`.
Set `BINGO_DATA` to use another folder.

## Files

- `tuples.json`: dimension tuples (remembered clue, memory error, writing style). The 20 starter tuples from the plan plus 22 written by a model. Not yet approved by the captain.
- `dev.jsonl`, `test.jsonl`: the splits. Each has 120 answerable cases and 10 unsupported cases.
- `frozen_test.json`: sha256 of `test.jsonl`. `build_dataset.py` refuses to change the test split unless `--refreeze` is given.
- `dataset_summary.json`: counts by slice.
- `results/baseline_dev.json`, `results/baseline_test.json`: baseline numbers.
- `review/captain_review.csv`, `review/captain_review.html`, `review/INSTRUCTIONS.md`: the captain review.
- `work/`: saved progress for every generation and filtering step.

## Steps

1. `python eval/m2/assign.py` picks 240 movies, splits them by movie into dev and test, and assigns tuples. Already done; rerunning would change the assignment.
2. `python eval/m2/generate.py --round N` writes one query per case and skips cases already done for that round. With `--reasons FILE` it regenerates only the cases listed in the file.
3. `python eval/m2/filter.py checks`, then `realism`, then `report`. Code checks catch title leaks, copied plot wording, meta text and near duplicates. The realism filter keeps scores 4 and 5.
4. `python eval/m2/build_dataset.py` writes the splits and freezes the test split.
5. `python eval/m2/run_baseline.py --split dev --modes bm25,semantic,hybrid`.
6. `python eval/m2/make_review.py` builds the review files.

## Semantic and hybrid

The live database holds the chunk embeddings from Cloudflare Workers AI @cf/baai/bge-m3. Use --vector-source db to call bingo.search_with_details, the same function the app uses. Every database query runs in a read-only transaction. Set SUPABASE_DB_URL or pass --db-url-file. Database access needs psycopg.

The default --vector-source file reads embeddings_state.json from the data folder. Query embeddings are cached in work/query_embeddings.json, which is not committed. Calls to Cloudflare for missing query embeddings happen only with --embed-queries, and need CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.

```
python eval/m2/run_baseline.py --split dev --modes bm25,semantic,hybrid --vector-source db --embed-queries
```

The test split is frozen. Running it needs --allow-frozen-test. The official baseline run of the test split is recorded in results/test_baseline_run.json, and the runner refuses to overwrite that baseline. The earlier BM25-only results are in results/preliminary_bm25_dev.json and results/preliminary_bm25_test.json. A table of the full baseline is in results/BASELINE.md. Use dev for comparisons and run the test split again only for the chosen final version.
