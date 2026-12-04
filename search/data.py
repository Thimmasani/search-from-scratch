"""Load Amazon ESCI (Shopping Queries Dataset) and build train / dev / test splits.

Files live in data/ (see README for the download commands).

Splits are made BY QUERY, never by row. If the same query appeared in both
train and test, a model could memorize its products and look better than it is.
"""
import hashlib
import os

import pandas as pd
import pyarrow.parquet as pq

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
EXAMPLES = os.path.join(DATA_DIR, "shopping_queries_dataset_examples.parquet")
PRODUCTS = os.path.join(DATA_DIR, "shopping_queries_dataset_products.parquet")

PRODUCT_COLS = [
    "product_id", "product_title", "product_brand", "product_color",
    "product_bullet_point", "product_description",
]


def _is_dev(query_id):
    """Deterministic 10% of train queries become dev. A hash, not a random
    draw, so the split is identical on every machine and every run."""
    h = hashlib.md5(str(query_id).encode()).hexdigest()
    return int(h, 16) % 10 == 0


def load_examples(locale="us", small=True):
    """Judgments table: one row per (query, product, label).

    small=True keeps ESCI's "reduced" set used by the official ranking task
    (Task 1): fewer queries, each with its full set of judged products.
    Adds a `split` column in {train, dev, test}. Test is ESCI's official test
    split; dev is carved out of official train.
    """
    d = pd.read_parquet(EXAMPLES)
    d = d[d.product_locale == locale]
    if small:
        d = d[d.small_version == 1]
    d = d.copy()
    dev = (d.split == "train") & d.query_id.map(_is_dev)
    d.loc[dev, "split"] = "dev"
    return d.reset_index(drop=True)


def load_products(product_ids=None, locale="us", columns=None):
    """Product table indexed by product_id. Pass a set of ids to keep memory
    small (the full file is 1.1 GB). `columns` picks which text fields to
    load (default: all); descriptions dominate memory, so ask only for what
    you use."""
    cols = ["product_id"] + [c for c in (columns or PRODUCT_COLS) if c != "product_id"]
    t = pq.read_table(
        PRODUCTS,
        columns=cols + ["product_locale"],
        filters=[("product_locale", "=", locale)],
    ).to_pandas()
    if product_ids is not None:
        t = t[t.product_id.isin(product_ids)]
    return t.drop(columns="product_locale").set_index("product_id")


def build_qrels(examples):
    """{query_id: {product_id: label}} for a judgments table."""
    qrels = {}
    for qid, pid, label in zip(examples.query_id, examples.product_id, examples.esci_label):
        qrels.setdefault(qid, {})[pid] = label
    return qrels


def query_text(examples):
    """{query_id: query string}."""
    return dict(zip(examples.query_id, examples["query"]))


def product_text(row, fields=("product_title",)):
    """Join chosen fields of a product row into one string, skipping missing."""
    parts = [row[f] for f in fields if isinstance(row[f], str) and row[f]]
    return " ".join(parts)
