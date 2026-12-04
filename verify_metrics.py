"""Check every metric against values worked out by hand.

Run before trusting any number from this repo:  python3 verify_metrics.py
Each case shows the arithmetic, so the expected value is checkable on paper.
"""
import math

from search.metrics import (average_precision, evaluate, ndcg_at_k,
                            recall_at_k, reciprocal_rank)


def close(a, b):
    return abs(a - b) < 1e-9


checks = []


def check(name, got, want):
    ok = (got is None and want is None) or (got is not None and want is not None and close(got, want))
    checks.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got {got}, want {want}")


# --- NDCG -----------------------------------------------------------------
judged = {"a": "E", "b": "S"}                      # gains 1.0 and 0.1
check("ndcg perfect order", ndcg_at_k(["a", "b"], judged, 2), 1.0)

# Swapped order. DCG = 0.1/log2(2) + 1.0/log2(3). Ideal = 1.0/log2(2) + 0.1/log2(3).
want = (0.1 / 1 + 1.0 / math.log2(3)) / (1.0 / 1 + 0.1 / math.log2(3))
check("ndcg swapped (~0.6876)", ndcg_at_k(["b", "a"], judged, 2), want)

# Cutoff: only the first slot counts. Got 0.1, ideal 1.0.
check("ndcg@1 wrong first slot", ndcg_at_k(["b", "a"], judged, 1), 0.1)

# An unjudged product scores 0, same as an Irrelevant one.
check("ndcg unjudged = 0", ndcg_at_k(["zzz", "a"], judged, 2),
      (1.0 / math.log2(3)) / (1.0 + 0.1 / math.log2(3)))

# No product with positive gain: NDCG is undefined, not 0.
check("ndcg undefined when all irrelevant", ndcg_at_k(["a"], {"a": "I"}, 1), None)

# --- MRR ------------------------------------------------------------------
check("mrr first hit at rank 3", reciprocal_rank(["x", "y", "a"], {"a": "E"}), 1 / 3)
check("mrr no hit retrieved", reciprocal_rank(["x", "y"], {"a": "E"}), 0.0)
check("mrr undefined with no Exact", reciprocal_rank(["a"], {"a": "S"}), None)

# --- Recall ---------------------------------------------------------------
two_exact = {"a": "E", "b": "E", "c": "S"}
check("recall@2 finds 1 of 2 Exact", recall_at_k(["a", "x", "b"], two_exact, 2), 0.5)
check("recall@3 finds 2 of 2 Exact", recall_at_k(["a", "x", "b"], two_exact, 3), 1.0)

# --- Average precision ----------------------------------------------------
# Hits at ranks 1 and 3: precision 1/1 and 2/3, divided by 2 relevant.
check("average precision (5/6)", average_precision(["a", "x", "b"], two_exact), 5 / 6)
# Second relevant product never retrieved: counts as 0 in the average.
check("average precision with a miss", average_precision(["a", "x"], two_exact), 0.5)

# --- evaluate(): averaging and missing queries ------------------------------
qrels = {1: {"a": "E"}, 2: {"b": "E"}}
run = {1: ["a"]}                                     # query 2 never answered
res = evaluate(run, qrels, ks=(1,), recall_ks=(1,))
check("missing query scored as a miss (mrr=0.5)", res["mrr"], 0.5)
check("both queries counted", res["n_queries"], 2)

print()
print("ALL PASS" if all(checks) else "SOME CHECKS FAILED")
raise SystemExit(0 if all(checks) else 1)
