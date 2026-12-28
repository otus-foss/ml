"""Validate synthetic source offsets and partition whole scenario families."""

import hashlib
import importlib.util
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from pipeline import MAX_CONTEXT, STATES, context, evidence, split

DATA = Path(__file__).resolve().parents[3] / "datasets" / "pruning"
SOURCES = ("requests", "history", "events")


def load(source):
    spec = importlib.util.spec_from_file_location(source, DATA / (source + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.rows()


def partition():
    seen, groups = set(), {}
    for source in SOURCES:
        rows = list(load(source))
        families = sorted({r["family"] for r in rows})
        assert len(families) == 10 and len(rows) == 40000
        for r in rows:
            family = r["family"]
            assert groups.setdefault(r["group"], family) == family
            key = json.dumps(
                [r[k] for k in ("history", "text", "later")], ensure_ascii=False
            )
            digest = hashlib.sha256(key.encode()).digest()
            if digest in seen:
                raise ValueError("Duplicated thread in " + family)
            seen.add(digest)
            end = 0
            for c in sorted(r["candidates"], key=lambda v: v["start"]):
                assert end <= c["start"] < c["end"] <= len(r["text"])
                assert (
                    r["text"][c["start"] : c["end"]] == c["text"]
                    and c["status"] in STATES
                )
                end = c["end"]
            role = (
                "dev"
                if family in families[-2:]
                else "cal"
                if family == families[-3]
                else "fit"
            )
            yield role, r


@lru_cache(maxsize=50000)
def pieces(text):
    _, spans = split({"text": text})
    return [(a, b, text[a:b]) for a, b in spans]


def prepare(output):
    counts, statuses, names = Counter(), Counter(), {}
    with (output / "examples.jsonl").open("x") as out:
        for role, r in partition():
            counts[role] += 1
            spans = pieces(r["text"])
            phrases = [s for _, _, s in spans]
            gold = {(c["start"], c["end"]): c["status"] for c in r["candidates"]}
            statuses.update(c["status"] for c in r["candidates"])
            turns = context(r)
            if turns is None or len(turns) > MAX_CONTEXT:
                raise ValueError("Invalid conversation context")
            sample = []
            for i, (a, b, phrase) in enumerate(spans):
                status = gold.get((a, b))
                if not status and any(x < b and a < y for x, y in gold):
                    counts["boundary_mismatch"] += 1
                    continue
                pairs = [
                    (names.setdefault(s, len(names)), f)
                    for s, f in evidence(phrases, i, turns)
                ]
                sample.append(
                    (
                        names.setdefault(phrase, len(names)),
                        pairs,
                        STATES.index(status) if status else -1,
                    )
                )
            counts[role + "_missed"] += len(gold) - sum(y >= 0 for _, _, y in sample)
            out.write(json.dumps([role, r["language"], r["group"], sample]) + "\n")
    (output / "names.json").write_text(json.dumps(list(names)))
    info = {"counts": counts, "statuses": statuses, "unique_phrases": len(names)}
    (output / "corpus.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    import sys

    prepare(Path(sys.argv[1]))
