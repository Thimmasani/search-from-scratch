"""One shared results table. Every level in the series appends rows here, so
all methods are compared on the same queries, labels and metrics.

Rows are keyed by (method, mode, split); re-running a method replaces its row
instead of duplicating it.
"""
import csv
import os

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "results.csv")
FIELDS = ["method", "mode", "split", "ndcg@10", "mrr", "recall@10", "recall@100", "map", "n_queries", "note"]


def save(method, mode, split, metrics, note=""):
    rows = load()
    rows = [r for r in rows if (r["method"], r["mode"], r["split"]) != (method, mode, split)]
    row = {"method": method, "mode": mode, "split": split, "note": note}
    for f in FIELDS[3:9]:
        row[f] = f"{metrics[f]:.4f}" if f in metrics and f != "n_queries" else (
            str(metrics[f]) if f in metrics else "")
    rows.append(row)
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def load():
    if not os.path.exists(PATH):
        return []
    with open(PATH, newline="") as fh:
        return list(csv.DictReader(fh))


def markdown(mode=None, split=None):
    """Render the table as markdown, optionally filtered."""
    rows = [r for r in load() if (mode is None or r["mode"] == mode) and (split is None or r["split"] == split)]
    head = "| method | mode | split | NDCG@10 | MRR | Recall@10 | Recall@100 | MAP | queries |"
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines = [head, sep]
    for r in rows:
        lines.append("| {method} | {mode} | {split} | {ndcg@10} | {mrr} | {recall@10} | {recall@100} | {map} | {n_queries} |"
                     .format(**{k: (v if v != "" else "-") for k, v in r.items()}))
    return "\n".join(lines)
