"""Reference solutions for notebooks/00_foundation.ipynb.

Try the exercises yourself first. The notebook's test cells tell you whether
you got them right; open this file only to compare approaches afterward.
"""
import math

GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked, judged, k):
    got = [GAINS[judged[p]] if p in judged else 0.0 for p in ranked[:k]]
    ideal = sorted((GAINS[l] for l in judged.values()), reverse=True)[:k]
    idcg = dcg(ideal)
    if idcg == 0:
        return None
    return dcg(got) / idcg


def reciprocal_rank(ranked, judged):
    exact = {p for p, l in judged.items() if l == "E"}
    if not exact:
        return None
    for i, p in enumerate(ranked):
        if p in exact:
            return 1 / (i + 1)
    return 0.0


def my_rank(candidates):
    """Example answer to the open exercise: shortest title first."""
    return {qid: sorted(cands, key=lambda p: len(titles[p])) for qid, cands in candidates.items()}
