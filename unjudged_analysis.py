"""How much of a corpus-mode ranking is unjudged, and what do those results look like?

Corpus mode scores any product ESCI did not judge for a query as gain 0.
This script measures how often that happens for the title-overlap baseline,
and prints a few unjudged top results so a human can decide whether they
look wrong or look like good answers the annotators never saw.

    python3 unjudged_analysis.py --split dev
"""
import argparse
from collections import Counter

from search import baselines
from search.data import build_qrels, load_examples, load_products, query_text

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev", choices=["dev", "test"])
ap.add_argument("--show", type=int, default=3, help="queries to print")
args = ap.parse_args()

ex = load_examples("us", small=True)
ev = ex[ex.split == args.split]
qrels, queries = build_qrels(ev), query_text(ev)
titles = load_products(set(ex.product_id)).product_title.to_dict()
index = baselines.TitleOverlapIndex(titles)

K = 10
judged_n = unjudged_n = 0
labels = Counter()
examples = []
for qid, j in qrels.items():
    for p in index.search(queries[qid], k=K):
        if p in j:
            judged_n += 1
            labels[j[p]] += 1
        else:
            unjudged_n += 1
            if len(examples) < 400:
                examples.append((qid, p))

total = judged_n + unjudged_n
print(f"title-overlap top-{K}, {args.split} split, {len(qrels)} queries")
print(f"  unjudged: {unjudged_n}/{total} = {unjudged_n / total:.1%}   (scored as gain 0)")
print(f"  judged:   {judged_n}/{total} = {judged_n / total:.1%}")
print("  label mix of the judged ones: " +
      ", ".join(f"{l}={labels[l] / judged_n:.1%}" for l in "ESCI"))
print()

# Unjudged top results for a few queries, shown next to the query.
shown = 0
seen = set()
for qid, _ in examples:
    if qid in seen or shown >= args.show:
        continue
    seen.add(qid)
    shown += 1
    print(f'query: "{queries[qid]}"')
    count = 0
    for p in index.search(queries[qid], k=K):
        if p not in qrels[qid] and count < 3:
            print(f"   UNJUDGED  {titles[p][:100]}")
            count += 1
    print()
