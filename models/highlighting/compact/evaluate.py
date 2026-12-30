"""Compare both readers in one invocation. Only report aggregates."""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from labels import labels, matches


def measure(encoded, live, stale):
    remaining = set(live)
    counts = Counter()
    for pair in encoded.split(",") if encoded else []:
        span = tuple(map(int, pair.split(":")))
        if any(matches(span, old) for old in stale):
            counts["obsolete"] += 1
            continue
        match = min((g for g in remaining if matches(span, g)),
                    key=lambda g: abs(g[0] - span[0]) + abs(g[1] - span[1]), default=None)
        if match is None:
            counts["unsupported"] += 1
        else:
            remaining.remove(match)
            counts["correct"] += 1
            counts["exact"] += span == match
    return set(live) - remaining, counts


def report(rows, results):
    totals = {amount: Counter() for amount in ("Less", "Balanced", "More")}
    timings = []
    for line, output in zip(rows, results, strict=True):
        live, stale = labels(json.loads(line))
        fields = output.rstrip("\n").split("\t")
        if fields == ["0"]:
            fields.extend(["0"] + [""] * 6)
        if len(fields) != 8:
            raise ValueError("Unexpected reader output")
        timings.append(int(fields[1]))
        for i, counts in enumerate(totals.values()):
            counts.update(messages=1, live=len(live), stale=len(stale))
            baseline, candidate = (measure(fields[j], live, stale) for j in (2+i, 5+i))
            counts.update(lost=len(baseline[0] - candidate[0]), gained=len(candidate[0] - baseline[0]))
            for name, (_, scores) in zip(("v1", "compact"), (baseline, candidate)):
                counts.update({name + "_" + key: value for key, value in scores.items()})
    return dict(amounts=totals, median_ns=statistics.median(timings))


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as rows:
        print(json.dumps(report(rows, sys.stdin), indent=2))
