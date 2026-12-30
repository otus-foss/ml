"""Score exact, rendered UTF-16 spans once per frozen run."""

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from corpus import load
from pipeline import DENSITIES, Reader


def report(assets, folder):
    from vendor.utf16 import Utf16Map

    frozen = folder / "heads.safetensors"
    reader = Reader(assets, frozen)
    rows = list(load("diagnostic"))
    totals = {}
    with (folder / "diagnostic.json").open("x") as file:
        totals["sha256"] = hashlib.sha256(frozen.read_bytes()).hexdigest()
        for density in DENSITIES:
            counts = Counter()
            pairs = defaultdict(list)
            durations = []
            for row in rows:
                mapping = Utf16Map(row["text"])
                labels = {
                    tuple(mapping.cp_range_to_u16(c["start"], c["end"])): c["status"]
                    for c in row["candidates"]
                }
                gold = {p for p, s in labels.items() if s == "active"}
                start = time.perf_counter()
                predicted = set(
                    map(tuple, reader.predict(row, minimum=0, density=density))
                )
                durations.append(time.perf_counter() - start)
                counts.update(labels.get(p, "other") for p in predicted)
                counts.update(
                    expected=len(gold),
                    selected=len(predicted),
                    exact=int(predicted == gold),
                )
                pairs[row["group"]].append(predicted == gold)
            assert all(len(v) == 2 for v in pairs.values())
            counts.update(pairs=len(pairs), correct_pairs=sum(map(all, pairs.values())))
            totals[str(density)] = dict(
                counts, median_ms=1000 * sorted(durations)[len(rows) // 2]
            )
        json.dump(totals, file, indent=2)
    print(totals)


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
