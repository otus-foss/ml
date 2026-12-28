"""Compare cached training features against fresh inference on a fixed sample of dev threads."""

import json
import sys
from collections import Counter
from pathlib import Path

from safetensors.torch import load_file

from corpus import partition
from pipeline import Reader


def check(assets, folder):
    reader = Reader(assets, folder / "heads.safetensors")
    names = json.loads((folder / "names.json").read_text())
    saved = dict(
        zip(names, load_file(folder / "vectors.safetensors")["vectors"], strict=True)
    )
    counts = Counter()
    for role, row in partition():
        if role != "dev":
            continue
        key = row["family"], row["language"]
        counts[key] += 1
        if counts[key] % 101:
            continue
        reader.cache.clear()
        fresh = reader.predict(row, 0)
        reader.cache.update({s: saved[s] for s in reader.cache})
        cached = reader.predict(row, 0)
        if cached != fresh:
            raise ValueError("Cache changed a selection")
        counts["verified"] += 1
        counts["selected"] += len(cached)
    print(counts["verified"], "threads verified,", counts["selected"], "marks")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
