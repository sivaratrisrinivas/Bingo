# M2 retrieval baseline

Retrieval metrics cover the 120 answerable cases in each split. Each case has one proposed relevant film.

| Split | Mode | recall@5 | recall@20 | recall@50 | MRR@10 | Unsupported with confident-looking top result |
|---|---|---:|---:|---:|---:|---:|
| dev | bm25 | 0.8417 (101/120) | 0.9083 (109/120) | 0.9500 (114/120) | 0.7521 | 0/10 |
| dev | semantic | 0.6083 (73/120) | 0.7750 (93/120) | 0.8583 (103/120) | 0.4946 | 1/10 |
| dev | hybrid | 0.8417 (101/120) | 0.9417 (113/120) | 0.9583 (115/120) | 0.7355 | 3/10 |
| test | bm25 | 0.8500 (102/120) | 0.8917 (107/120) | 0.9500 (114/120) | 0.7944 | 0/10 |
| test | semantic | 0.4917 (59/120) | 0.7083 (85/120) | 0.7667 (92/120) | 0.3918 | 3/10 |
| test | hybrid | 0.7917 (95/120) | 0.9167 (110/120) | 0.9417 (113/120) | 0.6908 | 1/10 |

The app has no abstention decision. A top result is counted as confident-looking when its score is at or above the median top score of answerable dev cases for the same mode. Per-slice results are in baseline_dev.json and baseline_test.json.

The test result is the official initial baseline on the frozen test split; see test_baseline_run.json.
