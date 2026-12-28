"""Evaluate a frozen export once per output directory. Print aggregate results only."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from train import checked, evaluate, exported, features, logistics, request_examples
import challenge


def signature(row):
    return tuple(re.sub(r"\d+", "#", row[k].casefold()) for k in ("old", "new"))


def main(directory):
    train = checked([*logistics.rows(), *request_examples.rows()])
    test = checked(challenge.rows())
    if {r["family"] for r in train} & {r["family"] for r in test}:
        raise ValueError("Overlapping families")
    seen = set(map(signature, train))
    clean = [r for r in test if signature(r) not in seen]
    path = directory / "model.npz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with (directory / "challenge.json").open("x") as report:
        y = np.array([r["label"] for r in clean])
        results = evaluate(y, exported(path, list(map(features, clean))))
        results.update(rows=len(clean), excluded=len(test) - len(clean), model_sha256=digest)
        json.dump(results, report, indent=2)
        print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
