"""Ranking metrics, written from scratch (no sklearn / pytrec_eval).

A "run" is {query_id: [product_id, product_id, ...]} ordered best-first.
A "qrels" is {query_id: {product_id: label}} with label in {"E", "S", "C", "I"}.
Products missing from a query's qrels are UNJUDGED and count as gain 0.
"""
import math

# Gains used by the official ESCI ranking task (Reddy et al., 2022).
# Exact is worth 10x a Substitute, which is worth 10x a Complement.
ESCI_GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def dcg(gains):
    """DCG with the log2(rank + 1) discount; rank starts at 1."""
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked, judged, k, gains=ESCI_GAINS):
    """NDCG@k for one query.

    ranked: list of product ids, best first.
    judged: {product_id: label} for this query.
    Returns None when the ideal DCG is 0 (no product has positive gain),
    because NDCG is undefined there. Callers skip those queries.
    """
    got = [gains[judged[p]] if p in judged else 0.0 for p in ranked[:k]]
    ideal = sorted((gains[l] for l in judged.values()), reverse=True)[:k]
    idcg = dcg(ideal)
    if idcg == 0:
        return None
    return dcg(got) / idcg


def reciprocal_rank(ranked, judged, relevant=("E",)):
    """1 / rank of the first relevant product; 0 if none is retrieved.
    Returns None if the query has no relevant product at all."""
    rel = {p for p, l in judged.items() if l in relevant}
    if not rel:
        return None
    for i, p in enumerate(ranked):
        if p in rel:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranked, judged, k, relevant=("E",)):
    """Fraction of the query's relevant products found in the top k."""
    rel = {p for p, l in judged.items() if l in relevant}
    if not rel:
        return None
    return len(rel & set(ranked[:k])) / len(rel)


def average_precision(ranked, judged, relevant=("E",)):
    """AP over the full list: mean of precision@i at each relevant hit,
    divided by the total number of relevant products (misses count as 0)."""
    rel = {p for p, l in judged.items() if l in relevant}
    if not rel:
        return None
    hits, total = 0, 0.0
    for i, p in enumerate(ranked):
        if p in rel:
            hits += 1
            total += hits / (i + 1)
    return total / len(rel)


def evaluate(run, qrels, ks=(10,), recall_ks=(10, 100)):
    """Average every metric over queries. Returns {metric_name: value}.

    Each metric is averaged only over queries where it is defined, and the
    number of such queries is reported as n_<metric> so nothing is hidden.
    A query missing from `run` is scored as an empty ranking (a miss), not
    skipped, so a system cannot look better by answering fewer queries.
    """
    acc = {}

    def add(name, v):
        if v is not None:
            acc.setdefault(name, []).append(v)

    for qid, judged in qrels.items():
        ranked = run.get(qid, [])
        for k in ks:
            add(f"ndcg@{k}", ndcg_at_k(ranked, judged, k))
        add("mrr", reciprocal_rank(ranked, judged))
        for k in recall_ks:
            add(f"recall@{k}", recall_at_k(ranked, judged, k))
        add("map", average_precision(ranked, judged))

    out = {}
    for name, vals in acc.items():
        out[name] = sum(vals) / len(vals)
        out["n_" + name] = len(vals)
    out["n_queries"] = len(qrels)
    return out
