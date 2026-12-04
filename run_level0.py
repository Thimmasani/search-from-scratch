"""Level 0: score the trivial baselines in both evaluation modes.

    python3 run_level0.py --split dev      # iterate here
    python3 run_level0.py --split test     # report this once, at the end
"""
import argparse
import time

from search import baselines, results
from search.data import build_qrels, load_examples, load_products, query_text
from search.metrics import ESCI_GAINS, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev", choices=["dev", "test"])
args = ap.parse_args()

t0 = time.time()
ex = load_examples("us", small=True)
train = ex[ex.split == "train"]
ev = ex[ex.split == args.split]
qrels = build_qrels(ev)
queries = query_text(ev)
print(f"split={args.split}: {len(qrels)} queries, {len(ev)} judgments, "
      f"{ev.shape[0] / len(qrels):.1f} judged products/query")

# Titles for every product in this dataset (also the corpus for corpus mode).
products = load_products(set(ex.product_id))
titles = products.product_title.to_dict()
print(f"corpus: {len(titles)} products  (loaded in {time.time() - t0:.0f}s)\n")

train_judged = list(train.product_id)                # one entry per (train query, product)
candidates = {qid: list(j) for qid, j in qrels.items()}

# ----- rerank mode ---------------------------------------------------------
MODE = "rerank"
runs = {
    "random": baselines.random_rank(candidates),
    "popularity": baselines.popularity_rank(candidates, train_judged),
    "title-overlap": baselines.title_overlap_rank(candidates, queries, titles),
    "oracle (upper bound)": baselines.oracle_rank(candidates, qrels, ESCI_GAINS),
    "reverse oracle (lower bound)": baselines.oracle_rank(candidates, qrels, ESCI_GAINS, reverse=True),
}
for name, run in runs.items():
    m = evaluate(run, qrels, ks=(10,), recall_ks=(10,))
    results.save(name, MODE, args.split, m)

# ----- corpus mode ---------------------------------------------------------
MODE = "corpus"
qids = list(qrels)
t1 = time.time()
index = baselines.TitleOverlapIndex(titles)
print(f"built title index in {time.time() - t1:.0f}s; ignoring {len(index.stop)} high-df tokens")
t1 = time.time()
runs = {
    "random": baselines.random_retrieve(qids, titles.keys()),
    "popularity": baselines.popularity_retrieve(qids, train_judged),
    "title-overlap": {qid: index.search(queries[qid]) for qid in qids},
}
print(f"title-overlap retrieved {len(qids)} queries in {time.time() - t1:.0f}s\n")
for name, run in runs.items():
    m = evaluate(run, qrels, ks=(10,), recall_ks=(10, 100))
    results.save(name, MODE, args.split, m)

for mode in ("rerank", "corpus"):
    print(f"### {mode} mode, {args.split} split")
    print(results.markdown(mode=mode, split=args.split))
    print()
