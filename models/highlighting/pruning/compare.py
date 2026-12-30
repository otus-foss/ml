"""Score both frozen readers on paired conversations with the length preference off."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from ordered import OrderedReader, authored, training
from pipeline import KEEP, Reader, select, split


def classify(a, b):
    left, right = a["later"], b["later"]
    if [m["text"] for m in left] == [m["text"] for m in right]:
        return "speaker"
    if left == right[::-1]:
        return "order"
    return "content"


def score(reader, rows):
    counts = Counter()
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        kind = classify(a, b)
        counts[kind] += 1
        reader.cache.clear()
        correct = True
        for row in (a, b):
            (c,) = row["candidates"]
            target = c["start"], c["end"]
            live = c["status"] == "active"
            body, spans = split(row)
            proposals = reader.proposals(row, body, spans) if spans else []
            kept = [p for p, v in proposals if v >= KEEP]
            marks = select(body, kept, 0.08) if kept else []
            hit = bool(body and body.offsets.cp_range_to_u16(*target) in marks)
            correct &= hit == live and len(marks) == int(live)
            counts["selected"] += len(marks)
            if live:
                counts["active"] += 1
                counts["segmented"] += target in spans
                counts["detected"] += any(
                    (p.start, p.end) == target for p, _ in proposals
                )
                counts["kept"] += any((p.start, p.end) == target for p in kept)
                counts["found"] += hit
                counts[row["lang"]] += hit
            elif hit:
                counts[c["status"]] += 1
                counts["stale_or_uncertain"] += 1
        counts["pairs"] += correct
        counts[kind + "_correct"] += correct
    return counts


def compare(assets, baseline, folder, *, reversals=False):
    paths = {"original": baseline, "ordered": folder / "timeline.safetensors"}
    report = {
        "weights": {
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()
        }
    }
    fit = {r["text"].casefold() for r in training()}
    source = folder / ("order.tsv" if reversals else "unseen.tsv")
    report["data"] = hashlib.sha256(source.read_bytes()).hexdigest()
    rows = list(authored(source))
    size = 16 if reversals else 48
    if reversals and any(
        classify(a, b) != "order" for a, b in zip(rows[::2], rows[1::2], strict=True)
    ):
        raise ValueError("Expected exact reversals")
    texts = {r["text"].casefold() for r in rows}
    if len(rows) != size * 2 or len(texts) != size or fit & texts:
        raise ValueError("Invalid split")
    result = "order.json" if reversals else "comparison.json"
    with (folder / result).open("x") as out:
        for name, reader in (("original", Reader), ("ordered", OrderedReader)):
            report[name] = score(reader(assets, paths[name]), rows)
        json.dump(report, out, indent=2)
        print(report)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:4]), reversals=sys.argv[4:] == ["--reversals"])
