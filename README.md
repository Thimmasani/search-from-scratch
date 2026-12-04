# E-commerce Search From Scratch

A series building product search from the simplest baseline up to research-level
methods (lexical, dense, two-tower, cross-encoder, learning to rank, LLM-based),
all measured on the same data with the same metrics. Roadmap:
`prep/ai_projects/01_SEARCH_ROADMAP.md`.

## Data

Amazon ESCI (Shopping Queries Dataset). Not committed; download into `data/`:

```
B=https://github.com/amazon-science/esci-data/raw/main/shopping_queries_dataset
mkdir -p data
curl -L -o data/shopping_queries_dataset_examples.parquet $B/shopping_queries_dataset_examples.parquet
curl -L -o data/shopping_queries_dataset_products.parquet $B/shopping_queries_dataset_products.parquet   # 1.1 GB
curl -L -o data/shopping_queries_dataset_sources.csv      $B/shopping_queries_dataset_sources.csv
```

Requires Python 3 with `pandas`, `pyarrow`, `numpy`.

## Structure

```
search/
  data.py        load ESCI, query-level train/dev/test splits, qrels
  metrics.py     NDCG@k, MRR, Recall@k, AP, from scratch
  baselines.py   random, popularity, title-overlap (+ oracle bounds)
  results.py     shared results table, one row per (method, mode, split)
verify_metrics.py      every metric checked against hand-computed values
run_level0.py          score the Level 0 baselines (--split dev|test)
unjudged_analysis.py   how much of a corpus-mode ranking is unjudged
results/results.csv    the shared table every level appends to
writing/               one article per level
```

## Lessons

Each lesson has an article (`writing/`), a Colab notebook (`notebooks/`), reference
solutions (`solutions/`) and a video outline (`video/`). See `LESSON_TEMPLATE.md`
for the structure and the release checklist.

| Lesson | Notebook |
|---|---|
| 0. Data, metrics, baselines | `notebooks/00_foundation.ipynb` |

Notebooks use the standard, unmodified ESCI files, downloaded by `search/download.py`
(about 1.2 GB). Notebooks are generated from `tools/make_notebook_NN.py`; edit that,
not the `.ipynb`. To verify a notebook runs end to end:
`python3 tools/make_notebook_00.py --solved`, then execute `/tmp/00_foundation_solved.ipynb`.

## Level 0 usage

```
python3 verify_metrics.py
python3 run_level0.py --split dev      # iterate on dev
python3 run_level0.py --split test     # report test once
python3 unjudged_analysis.py --split dev
```

## Conventions

- Splits are by query. Dev is 10% of official train, chosen by a hash of query id.
- Gains: E=1.0, S=0.1, C=0.01, I=0 (ESCI paper's ranking task).
- Two modes: `rerank` (rank each query's ~20 judged products) and `corpus`
  (search all products; unjudged counts as 0).
- Tune on dev, report test once.
