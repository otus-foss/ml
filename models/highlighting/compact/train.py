"""Train on fit + generated conversations. Calibrate on the separate cal split."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.linear_model import LogisticRegression

from labels import labels, matches

WIDTH = 480
LOCAL = 256


def read(paths):
    offsets, indices, states, pairs = [0], [], [], []
    for raw, features in paths:
        with raw.open() as rows, features.open() as extracted:
            for line, result in zip(rows, extracted, strict=True):
                live, stale = labels(json.loads(line))
                yes, no = [], []
                for item in result.rstrip().split("\t")[1:]:
                    a, b, bits = item.split(":")
                    span = int(a), int(b)
                    active = any(matches(span, g) for g in live)
                    old = any(matches(span, g) for g in stale)
                    (yes if active else no).append(len(states))
                    states.append(1 if active else -1 if old else 0)
                    indices.extend(map(int, bits.split(",")))
                    offsets.append(len(indices))
                pairs.extend((i, j) for i in yes for j in no)
    x = csr_matrix((np.ones(len(indices)), indices, offsets), shape=(len(states), WIDTH))
    return x, np.array(states), np.array(pairs)


def fit(x, y):
    return LogisticRegression(solver="liblinear", C=0.25, class_weight="balanced",
                              fit_intercept=False, random_state=0, max_iter=300).fit(x, y).coef_[0]


def quantize(weights):
    return np.rint(weights * (127 / np.max(np.abs(weights)))).astype("int8")


def calibrate(cal, truth, heads, out):
    proposer, veto, ranker = heads
    proposed = cal @ proposer >= 0
    scores = cal @ veto
    baseline = cal[:, 52].toarray().ravel() > 0  # Mail's 1100-point cutoff
    active, stale = truth == 1, truth == -1
    precision = active[baseline].mean()
    limit = 0.65 * stale[baseline].sum()
    options = []
    for threshold in range(0, int(scores.max()) + 1):
        keep = proposed & (scores >= threshold)
        hits = (keep & active).sum()
        if not hits or (keep & stale).sum() > limit or hits < precision * keep.sum():
            continue
        options.append((2 * hits / (keep.sum() + active.sum()), threshold))
    if not options:
        raise ValueError("No threshold satisfies the calibration constraints")
    f1, threshold = max(options)
    print("calibrated F1", f1, "threshold", threshold)
    with out.open("xb") as stream:
        stream.write(b"OCH2" + threshold.to_bytes(2, "big") + b"".join(h.tobytes() for h in heads))


def train(quality, work):
    x, y, pairs = read([(quality / "fit.jsonl", work / "fit.tsv"),
                        (work / "threads.jsonl", work / "threads.tsv")])
    cal, truth, _ = read([(quality / "cal.jsonl", work / "cal.tsv")])
    proposer = np.pad(fit(x[:, :LOCAL], y != 0), (0, WIDTH - LOCAL))
    pruner = fit(x, y == 1)
    differences = x[pairs[:, 0]] - x[pairs[:, 1]]
    ranker = fit(vstack([differences, -differences]), np.repeat([1, 0], len(pairs)))
    positive = truth == 1
    # Allow 2 percent proposal loss on active calibration candidates.
    proposer[0] -= np.quantile(cal[positive] @ proposer, 0.02, method="lower")
    proposed = cal @ quantize(proposer) >= 0
    options = []
    for cutoff in np.arange(-4, 4.01, 0.25):
        adjusted = pruner.copy()
        adjusted[0] -= cutoff
        head = quantize(adjusted)
        keep = proposed & (cal @ head >= 0)
        f1 = 2 * (keep & positive).sum() / (keep.sum() + positive.sum())
        options.append((f1, cutoff, head))
    f1, cutoff, veto = max(options, key=lambda option: option[0])
    print(len(y), "candidates,", len(pairs), "pairs, initial F1", f1, "cutoff", cutoff)
    calibrate(cal, truth, (quantize(proposer), veto, quantize(ranker)), work / "compact.bin")


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:]))
