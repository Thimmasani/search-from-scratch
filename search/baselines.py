"""Level 0 baselines. None of these learn anything about relevance.

Two evaluation modes (explained in the article):

  rerank  : each query ranks only the products ESCI already judged for it
            (about 20 per query). This is ESCI's official Task 1 setup.
  corpus  : each query searches the whole product pool. Anything ESCI did not
            judge for that query is scored as gain 0, whether or not it is
            actually a good result. This penalises a system for finding good
            products the annotators never saw.
"""
import random
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text):
    return TOKEN.findall(text.lower())


# ---------------------------------------------------------------------------
# rerank mode: input is {query_id: [candidate product ids]}
# ---------------------------------------------------------------------------

def random_rank(candidates, seed=0):
    """Shuffle each query's candidates. Floor for rerank mode."""
    rng = random.Random(seed)
    run = {}
    for qid, cands in candidates.items():
        c = sorted(cands)                  # fixed starting order, so the seed alone decides
        rng.shuffle(c)
        run[qid] = c
    return run


def popularity_rank(candidates, train_judged, seed=0):
    """Rank by how many TRAIN queries a product was judged for (an exposure
    proxy: products that match many queries are generic or well-stocked).
    Uses train labels' presence only, never the test labels. Ties random."""
    freq = Counter(train_judged)
    rng = random.Random(seed)
    run = {}
    for qid, cands in candidates.items():
        c = sorted(cands)
        rng.shuffle(c)                     # random order first, then a stable sort keeps it for ties
        c.sort(key=lambda p: -freq.get(p, 0))
        run[qid] = c
    return run


def title_overlap_rank(candidates, queries, titles, seed=0):
    """Rank by the fraction of query tokens that appear in the product title."""
    rng = random.Random(seed)
    run = {}
    for qid, cands in candidates.items():
        q = set(tokens(queries[qid]))
        c = sorted(cands)
        rng.shuffle(c)
        if q:
            c.sort(key=lambda p: -len(q & set(tokens(titles[p]))) / len(q))
        run[qid] = c
    return run


def oracle_rank(candidates, qrels, gains, reverse=False):
    """Sort by the true label. The best (or, reversed, worst) possible ranking.
    Not a real system. It brackets the scale: a metric that does not give
    1.0 for the oracle is broken."""
    run = {}
    for qid, cands in candidates.items():
        j = qrels[qid]
        run[qid] = sorted(cands, key=lambda p: gains[j[p]], reverse=not reverse)
    return run


# ---------------------------------------------------------------------------
# corpus mode: input is a corpus {product_id: title}; output top-k per query
# ---------------------------------------------------------------------------

def random_retrieve(query_ids, corpus_ids, k=100, seed=0):
    """k random products per query. Floor for corpus mode."""
    rng = random.Random(seed)
    ids = sorted(corpus_ids)
    return {qid: rng.sample(ids, k) for qid in query_ids}


class TitleOverlapIndex:
    """Inverted index scoring each product by how many distinct query tokens
    its title contains. Tokens in more than `max_df` of titles ("for", "with",
    "and") are ignored so one query cannot touch half the corpus.

    This is the crudest possible lexical retriever: no IDF, no length
    handling. Level 1 replaces it with TF-IDF and BM25.
    """

    def __init__(self, titles, max_df=0.05, seed=0):
        self.postings = {}
        n = len(titles)
        rng = random.Random(seed)
        # Fixed per-product jitter, so ties break the same way on every run.
        self.jitter = {}
        for pid, title in titles.items():
            self.jitter[pid] = rng.random()
            for t in set(tokens(title)):
                self.postings.setdefault(t, []).append(pid)
        self.stop = {t for t, p in self.postings.items() if len(p) > max_df * n}

    def search(self, query, k=100):
        q = {t for t in tokens(query) if t not in self.stop}
        if not q:
            return []
        score = Counter()
        for t in q:
            for pid in self.postings.get(t, ()):
                score[pid] += 1
        best = sorted(score.items(), key=lambda kv: (-kv[1], self.jitter[kv[0]]))[:k]
        return [pid for pid, _ in best]


def popularity_retrieve(query_ids, train_judged, k=100):
    """The same top-k most-judged products for every query."""
    top = [p for p, _ in Counter(train_judged).most_common(k)]
    return {qid: list(top) for qid in query_ids}
