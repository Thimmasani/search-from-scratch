"""Download the standard, unmodified Amazon ESCI files into data/.

Idempotent: files already present with the expected size are skipped, and a
partial download is detected by size and rejected, not silently used.
"""
import os
import urllib.request

from search.data import DATA_DIR

BASE = "https://github.com/amazon-science/esci-data/raw/main/shopping_queries_dataset"
FILES = {
    "shopping_queries_dataset_examples.parquet": 51_286_808,
    "shopping_queries_dataset_products.parquet": 1_108_857_465,
    "shopping_queries_dataset_sources.csv": 1_682_802,
}


def _progress(name):
    last = [-1]

    def hook(blocks, block_size, total):
        if total <= 0:
            return
        pct = min(100, int(blocks * block_size * 100 / total))
        if pct != last[0] and pct % 10 == 0:
            last[0] = pct
            print(f"  {name}: {pct}%")
    return hook


def ensure_esci(data_dir=DATA_DIR):
    os.makedirs(data_dir, exist_ok=True)
    for name, size in FILES.items():
        path = os.path.join(data_dir, name)
        if os.path.exists(path) and os.path.getsize(path) == size:
            print(f"ok       {name}")
            continue
        print(f"download {name} ({size / 1e6:.0f} MB)")
        urllib.request.urlretrieve(f"{BASE}/{name}", path, _progress(name))
        got = os.path.getsize(path)
        if got != size:
            os.remove(path)
            raise RuntimeError(
                f"{name}: downloaded {got} bytes, expected {size}. "
                "The file may have been updated upstream or the download was cut off; try again."
            )
    print("ESCI data ready in", data_dir)


if __name__ == "__main__":
    ensure_esci()
