"""Measure transfer to the earlier synthetic development sample, without fitting on it."""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from core import check, read
from measure import covers, supported
from predict_model import select as legacy
from samples import balanced
from vendor.import_shards import convert

from pipeline import DENSITIES, Candidate, Reader, count_units, select, split


def replay(quality, assets, folder, model="original"):
    path = quality / "dev.jsonl"
    check(path, read(quality / "manifest.json")["splits"]["dev"]["sha256"])
    rows = balanced(list(map(json.loads, path.read_bytes().splitlines())))[:1536]
    if model == "ordered":
        from ordered import OrderedReader

        reader = OrderedReader(assets, folder / "timeline.safetensors")
    elif model == "original":
        reader = Reader(assets, folder / "heads.safetensors")
    else:
        raise ValueError(model)
    counts = Counter()
    for row in rows:
        item, gold = convert(row)
        body, _ = split(item)
        if body is None:
            counts["skipped"] += 1
            continue
        probes = [
            Candidate(c["start"], c["end"], count_units(c["text"]), 1.0)
            for c in row["spans"]
        ]
        for density in DENSITIES:
            key = str(density)
            counts[key + "_legacy"] += len(legacy(body, probes, 0.5, density))
            counts[key + "_adaptive"] += len(select(body, probes, density))
        counts["gold"] += len(gold)
        if body.units < 150:
            continue
        prediction = reader.predict(item)
        counts.update(
            eligible=1,
            facts=len(gold),
            selected=len(prediction),
            supported=sum(supported(p, gold) for p in prediction),
            found=sum(any(covers(p, g) for p in prediction) for g in gold),
        )
        stale = [
            body.offsets.cp_range_to_u16(c["start"], c["end"])
            for c in row["candidates"]
            if c["status"] in {"withdrawn", "completed"}
        ]
        counts["obsolete"] += sum(
            any(a < d and c < b for c, d in stale) for a, b in prediction
        )
    print(counts)
    (folder / "replay.json").write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    replay(*map(Path, sys.argv[1:4]), *sys.argv[4:])
