"""Builds notebooks/00_foundation.ipynb from readable cell definitions.

    python3 tools/make_notebook_00.py            # learner version (exercises are stubs)
    python3 tools/make_notebook_00.py --solved   # writes /tmp copy with solutions filled in,
                                                 # used to verify the notebook runs end to end

Edit the cells here, not the .ipynb JSON.
"""
import inspect
import os
import sys

import nbformat as nbf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solutions import lesson00 as sol  # noqa: E402

SOLVED = "--solved" in sys.argv
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text, solution=None):
    """A code cell. In --solved mode, `solution` replaces the learner's stub."""
    cells.append(nbf.v4.new_code_cell((solution if (SOLVED and solution) else text).strip("\n")))


# ---------------------------------------------------------------------------
md("""
# Lesson 0: Data, Metrics, and What a Baseline Means
*Building E-commerce Search From Scratch*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Thimmasani/search-from-scratch/blob/main/notebooks/00_foundation.ipynb)

**After this lesson you can:**
1. Explain what the four ESCI labels mean and why splits must be made by query.
2. Compute DCG, NDCG@k and MRR by hand and in code, and say what each one rewards.
3. Say what a random ranking and a perfect ranking score on this data, and why that matters.
4. Explain why the same system scored 0.68 in one evaluation setup and 0.25 in another.

**Time:** about 45 minutes. **Hardware:** CPU is enough. **Download:** about 1.2 GB (the standard, unmodified ESCI files).

**How this notebook works.** Three kinds of cells:
- **Run cells** you just execute and read.
- **Exercise cells** with `# YOUR CODE HERE`. Fill them in. The test cell below each tells you PASS or FAIL.
- **Predict cells.** Write your guess *before* running the next cell. Guessing first is how the result sticks.

Reference solutions are in `solutions/lesson00.py`. Open them only after you try.
""")

md("## 0. Setup")
code('''
import os, sys, subprocess

IN_COLAB = "google.colab" in sys.modules
REPO = "https://github.com/Thimmasani/search-from-scratch"

if IN_COLAB:
    if not os.path.exists("search-from-scratch"):
        subprocess.run(["git", "clone", REPO], check=True)
    os.chdir("search-from-scratch")
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")                      # running locally from notebooks/
sys.path.insert(0, os.getcwd())
print("working directory:", os.getcwd())
''')
code('''
from search.download import ensure_esci
ensure_esci()                           # skips files that are already there
''')

md("""
## 1. The data: Amazon ESCI

Each row is a real shopping **query**, a **product**, and a human **label**:

| label | meaning | gain used for NDCG |
|---|---|---|
| **E**xact | satisfies the query | 1.0 |
| **S**ubstitute | not what was asked for, but could work | 0.1 |
| **C**omplement | goes with what was asked for | 0.01 |
| **I**rrelevant | no | 0.0 |

We use the US locale of the *reduced* version, the one used by ESCI's official ranking task.
""")
code('''
import pandas as pd
from search.data import load_examples, load_products, build_qrels, query_text

ex = load_examples("us", small=True)
print(f"{ex.query_id.nunique():,} queries, {len(ex):,} judgments, {ex.product_id.nunique():,} products")
print()
print(ex.esci_label.value_counts(normalize=True).round(3).to_string())
ex[["query", "product_id", "esci_label", "split"]].head()
''')
code('''
products = load_products(set(ex.product_id), columns=["product_title", "product_brand"])
titles = products.product_title.to_dict()

# One query, with every product that was judged for it.
qid = ex.query_id.iloc[0]
rows = ex[ex.query_id == qid].sort_values("esci_label")
print(f'query: "{rows["query"].iloc[0]}"   ({len(rows)} judged products)\\n')
for _, r in rows.head(12).iterrows():
    print(f"  {r.esci_label}  {titles[r.product_id][:90]}")
''')

md("""
### Splits are made by query, not by row
If the same query is in both train and test, a model can memorise that query's products and look better than it is.
Run the next cell to see how bad a row-level split is.
""")
code('''
import numpy as np

# Wrong way: split rows at random.
rng = np.random.default_rng(0)
is_test = rng.random(len(ex)) < 0.2
queries_in_train = set(ex.query_id[~is_test])
leaked = np.mean([q in queries_in_train for q in set(ex.query_id[is_test])])
print(f"row-level split: {leaked:.1%} of test queries also appear in train")

# Right way: ESCI's own split is by query, and dev is carved out of train by query.
print()
for s in ["train", "dev", "test"]:
    print(f"{s:5s}: {ex[ex.split == s].query_id.nunique():>6,} queries")
overlap = set(ex.query_id[ex.split == "train"]) & set(ex.query_id[ex.split == "test"])
print("train/test query overlap:", len(overlap))
''')

md("""
## 2. Metrics from scratch

A search system returns a ranked list. We want one number saying how good the ranking is, and we want it to
reward putting the best products first.

**DCG** (discounted cumulative gain) adds up the gain of each result, divided by a discount that grows with position:

$$\\text{DCG@k} = \\sum_{i=1}^{k} \\frac{\\text{gain}_i}{\\log_2(i + 1)}$$

Position 1 is divided by $\\log_2 2 = 1$, position 2 by $\\log_2 3 \\approx 1.58$, position 10 by $\\log_2 11 \\approx 3.46$.

**NDCG** divides by the DCG of the best possible ordering (the *ideal* DCG), so the result is between 0 and 1.

**Worked example.** One Exact product `a` (gain 1.0) and one Substitute `b` (gain 0.1). We rank `[b, a]`:

```
DCG    = 0.1/log2(2) + 1.0/log2(3) = 0.1 + 0.6309 = 0.7309
ideal  = 1.0/log2(2) + 0.1/log2(3) = 1.0 + 0.0631 = 1.0631
NDCG@2 = 0.7309 / 1.0631           = 0.6876
```

**MRR** (mean reciprocal rank) looks only at where the *first* Exact product appears: `1/rank`.
First hit at rank 3 gives 1/3.

### Exercise 1: `dcg`
""")
code('''
import math

def dcg(gains):
    """gains: gain values in ranked order, first item is position 1.
    Return the sum of gain / log2(position + 1)."""
    # YOUR CODE HERE
    raise NotImplementedError
''', solution="import math\n\n" + inspect.getsource(sol.dcg))
code('''
import math

def check(name, got, want):
    ok = (got is None and want is None) or (got is not None and want is not None and abs(got - want) < 1e-9)
    print(("PASS" if ok else "FAIL"), name, "" if ok else f"-> got {got}, want {want}")

check("dcg of empty list", dcg([]), 0.0)
check("dcg of one item", dcg([0.5]), 0.5)
check("dcg([1.0, 0.1])", dcg([1.0, 0.1]), 1.0 + 0.1 / math.log2(3))
check("dcg([0.1, 1.0])", dcg([0.1, 1.0]), 0.1 + 1.0 / math.log2(3))
''')

md("""
### Exercise 2: `ndcg_at_k`
`ranked` is a list of product ids, best first. `judged` maps product id to a label (`"E"`, `"S"`, ...).
A product missing from `judged` is unjudged and counts as gain 0.
Return `None` if the ideal DCG is 0, because NDCG is undefined there.
""")
code('''
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}

def ndcg_at_k(ranked, judged, k):
    # YOUR CODE HERE
    raise NotImplementedError
''', solution="GAINS = {\"E\": 1.0, \"S\": 0.1, \"C\": 0.01, \"I\": 0.0}\n\n" + inspect.getsource(sol.ndcg_at_k))
code('''
j = {"a": "E", "b": "S"}
check("perfect order", ndcg_at_k(["a", "b"], j, 2), 1.0)
check("swapped order (0.6876 in the worked example)", ndcg_at_k(["b", "a"], j, 2),
      (0.1 + 1.0 / math.log2(3)) / (1.0 + 0.1 / math.log2(3)))
check("cutoff k=1, wrong first slot", ndcg_at_k(["b", "a"], j, 1), 0.1)
check("unjudged product counts as 0", ndcg_at_k(["zzz", "a"], j, 2),
      (1.0 / math.log2(3)) / (1.0 + 0.1 / math.log2(3)))
check("undefined when nothing is relevant", ndcg_at_k(["a"], {"a": "I"}, 1), None)
''')

md("""
### Exercise 3: `reciprocal_rank`
Return `1 / rank` of the first **Exact** product in `ranked`. Return `0.0` if none appears.
Return `None` if the query has no Exact product at all.
""")
code('''
def reciprocal_rank(ranked, judged):
    # YOUR CODE HERE
    raise NotImplementedError
''', solution=inspect.getsource(sol.reciprocal_rank))
code('''
check("first hit at rank 3", reciprocal_rank(["x", "y", "a"], {"a": "E"}), 1 / 3)
check("hit at rank 1", reciprocal_rank(["a", "x"], {"a": "E"}), 1.0)
check("no hit in the list", reciprocal_rank(["x", "y"], {"a": "E"}), 0.0)
check("substitute does not count", reciprocal_rank(["a"], {"a": "S"}), None)
''')

md("""
### Does your code match the library on real data?
The repo's `search/metrics.py` has an independent implementation. If yours matches it on 500 real queries,
that is stronger evidence than the hand-made tests. We use a random ranking, so nothing about it is special.
""")
code('''
from search import baselines
from search.metrics import ndcg_at_k as lib_ndcg, reciprocal_rank as lib_rr

dev = ex[ex.split == "dev"]
qrels = build_qrels(dev)
queries = query_text(dev)
candidates = {q: list(j) for q, j in qrels.items()}
run = baselines.random_rank(candidates)

mismatches = 0
for q in list(qrels)[:500]:
    a, b = ndcg_at_k(run[q], qrels[q], 10), lib_ndcg(run[q], qrels[q], 10)
    c, d = reciprocal_rank(run[q], qrels[q]), lib_rr(run[q], qrels[q])
    same = lambda x, y: (x is None and y is None) or (x is not None and y is not None and abs(x - y) < 1e-9)
    mismatches += not (same(a, b) and same(c, d))
print("queries where yours and the library disagree:", mismatches, "of 500")
''')

md("""
## 3. Baselines that learn nothing about relevance

Before building anything clever, score systems that cannot be good. They tell us what a number *means*.

- **random**: shuffle the candidates.
- **popularity**: rank by how many train queries a product was judged for.
- **title-overlap**: rank by the fraction of query words found in the product title.
- **oracle**: sort by the true label. The best possible score. **reverse oracle**: the worst.

### Predict
Before running the next cell, write your guess for the **random** baseline's NDCG@10 (a number from 0 to 1).
Remember that a perfect ranking scores 1.0.
""")
code('''
my_guess_random_ndcg = None      # <- replace None with your guess, e.g. 0.3
''')
code('''
from search.metrics import evaluate, ESCI_GAINS

train_judged = list(ex[ex.split == "train"].product_id)
runs = {
    "random": baselines.random_rank(candidates),
    "popularity": baselines.popularity_rank(candidates, train_judged),
    "title-overlap": baselines.title_overlap_rank(candidates, queries, titles),
    "oracle (upper bound)": baselines.oracle_rank(candidates, qrels, ESCI_GAINS),
    "reverse oracle (lower bound)": baselines.oracle_rank(candidates, qrels, ESCI_GAINS, reverse=True),
}
table = pd.DataFrame({name: evaluate(r, qrels, ks=(10,), recall_ks=(10,)) for name, r in runs.items()}).T
table = table[["ndcg@10", "mrr", "recall@10", "map"]].round(4)
print(f"dev split, rerank mode, {len(qrels)} queries\\n")
print(table.to_string())
print(f"\\nyour guess for random NDCG@10: {my_guess_random_ndcg}   actual: {table.loc['random', 'ndcg@10']}")
''')
code('''
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3))
table["ndcg@10"].plot.barh(ax=ax, color="#4c72b0")
ax.set_xlim(0, 1); ax.set_xlabel("NDCG@10 (dev, rerank mode)"); ax.invert_yaxis()
for i, v in enumerate(table["ndcg@10"]):
    ax.text(v + 0.01, i, f"{v:.2f}", va="center")
plt.tight_layout(); plt.show()
''')
md("""
**Read the table before moving on.**
- Random is not near 0. 43.5% of judged products here are Exact (about 8.7 per query), so a shuffle already puts several near the top.
  In this evaluation the usable range is roughly 0.57 to 1.0, and a system at 0.65 is closer to random than the number suggests.
- Popularity scores *below* random. Why might a product that is judged for many queries be a worse answer for any one of them?
- The oracle's Recall@10 is below 1. Why? (Hint: average Exact products per query is about 8.7, and some queries have many more.)
""")

md("""
## 4. Same system, different score

So far each query ranked only its own ~20 judged products (**rerank mode**).
A real search engine searches *everything*. In **corpus mode** each query searches all 482,105 products,
and any product ESCI did not judge for that query scores as gain 0, even if it is a good answer.

### Predict
Title-overlap scored about 0.68 in rerank mode. Write your guess for its NDCG@10 in corpus mode,
and for the fraction of its top-10 results that were never judged for that query.
""")
code('''
my_guess_corpus_ndcg = None
my_guess_unjudged_fraction = None
''')
code('''
index = baselines.TitleOverlapIndex(titles)          # inverted index over all 482k titles
corpus_run = {q: index.search(queries[q], k=100) for q in qrels}
m = evaluate(corpus_run, qrels, ks=(10,), recall_ks=(10, 100))

judged_n = unjudged_n = 0
for q in qrels:
    for p in corpus_run[q][:10]:
        if p in qrels[q]: judged_n += 1
        else: unjudged_n += 1
frac = unjudged_n / (judged_n + unjudged_n)

print(f"title-overlap, corpus mode:  NDCG@10 = {m['ndcg@10']:.4f}   (rerank mode: {table.loc['title-overlap','ndcg@10']:.4f})")
print(f"unjudged share of top-10:    {frac:.1%}")
print(f"\\nyour guesses: NDCG {my_guess_corpus_ndcg}, unjudged {my_guess_unjudged_fraction}")
''')
code('''
shown = 0
for q in qrels:
    unj = [p for p in corpus_run[q][:10] if p not in qrels[q]]
    if len(unj) >= 3 and shown < 4:
        shown += 1
        print(f'query: "{queries[q]}"')
        for p in unj[:3]:
            print("   UNJUDGED ", titles[p][:95])
        print()
''')
md("""
**Decide for each query above:** would a shopper be happy with those unjudged results, or are they wrong?
Some are wrong (the system ignores words like "without"). Others look right, and nobody labelled them.
The score cannot tell the two apart, so corpus-mode numbers are *pessimistic*, not exact.
This is why every later lesson reports both modes.
""")

md("""
## 5. Your turn: write a baseline

Write a ranking function that takes `candidates` (`{query_id: [product ids]}`) and returns the same kind of dict
with each list reordered. Ideas: shortest title first; products whose brand appears in the query first;
products with a color or brand missing last.

**Predict first:** will your idea beat title-overlap (about 0.68)? Beat random (about 0.57)?
Then run it.
""")
code('''
def my_rank(candidates):
    # Replace this with your idea. Right now it returns the candidates unchanged.
    return {qid: list(cands) for qid, cands in candidates.items()}
''', solution=inspect.getsource(sol.my_rank))
code('''
mine = evaluate(my_rank(candidates), qrels, ks=(10,), recall_ks=(10,))
print(f"your baseline  NDCG@10 = {mine['ndcg@10']:.4f}   MRR = {mine['mrr']:.4f}")
print(f"random         NDCG@10 = {table.loc['random','ndcg@10']:.4f}")
print(f"title-overlap  NDCG@10 = {table.loc['title-overlap','ndcg@10']:.4f}")
''')

md("""
## Checkpoint: answer in your own words before reading the article
1. Why do we split by query and not by row?
2. Why is a random ranking's NDCG@10 about 0.57 here and not near 0?
3. What does NDCG reward that MRR does not, and the reverse?
4. Title-overlap scored 0.68 in one setup and 0.25 in another. What changed, and which number would you quote?
5. A teammate reports "NDCG 0.70". What three questions do you ask before believing it?

## Takeaways
- A metric is only meaningful next to a floor (random) and a ceiling (oracle). Always measure both.
- Evaluation setup (rerank vs corpus, which gains, which split) moves a score as much as the model does.
- Unjudged is not the same as irrelevant. Treat corpus-mode scores as pessimistic.

**Next:** Lesson 1 builds an inverted index and BM25 from scratch and beats title-overlap, measured on the same table.
""")

# ---------------------------------------------------------------------------
nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []},
}
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = "/tmp/00_foundation_solved.ipynb" if SOLVED else os.path.join(root, "notebooks", "00_foundation.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
