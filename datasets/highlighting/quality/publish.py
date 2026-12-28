"""Publish immutable split files only after validation, isolation and source rechecks."""
import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import regex

from audit import cross_split, cues, describe, split
from overlap import deduplicate
from records import HERE, ML, SOURCES, TOOLS, parse, pinned, sha

POLICY = "c152087a56c8d4d74a17f6eaf69fac58d2713bcde5c9ea17cbc85e46843de4f3"


def provenance():
    files = [HERE / f for f in ("records.py", "overlap.py", "publish.py", "audit.py", "POLICY.md", "check.py")]
    files += [TOOLS / "validation.py", TOOLS / "duplicates.py"]
    files += [ML / "models/highlighting/transformer/vendor" / f for f in ("units.py", "utf16.py")]
    hashes = {str(p.relative_to(ML)): sha(p.read_bytes()) for p in files}
    if hashes["datasets/highlighting/quality/POLICY.md"] != POLICY:
        raise ValueError("split policy changed")
    return dict(python=platform.python_version(), regex=regex.__version__, files=hashes)


def load(data, keys, partial):
    records, sources, missing, rejected = [], {}, {}, {}
    invalid_ids = set()
    for key in keys:
        try:
            blob, source = pinned(data/key)
        except (OSError, ValueError) as exc:
            missing[key] = str(exc)
            continue
        sources[key] = source
        lines = blob.splitlines()
        source["lines"] = len(lines)
        print(key, len(lines), "rows", file=sys.stderr, flush=True)
        for line, raw in enumerate(lines, 1):
            try:
                records.append(parse(raw, key, line))
            except (ValueError, RecursionError) as exc:
                rejected[f"{key}:{line}"] = str(exc)
                try:
                    failed = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                if isinstance(failed, dict) and isinstance(failed.get("id"), str):
                    invalid_ids.add(failed["id"])
    for row in records:
        if row.data["id"] in invalid_ids:
            rejected[row.location] = "duplicate_id"
    if missing and not partial:
        raise ValueError(f"unavailable inputs {missing}")
    return records, sources, missing, rejected


def render(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def report(manifest, audit):
    out = ["# Highlighting dataset", "",
           f"Accepted {manifest['accepted']:,} original rows from {len(manifest['sources'])} generators. "
           f"Quarantined {manifest['quarantined']:,}. The source files contain {manifest['received']:,} rows. "
           f"Missing or unverified generators: {', '.join(manifest['omitted']) or 'none'}.", "",
           "## Diversity", "",
           "| File | Generators | Rows | Families | Digit-masked bodies | Contexts without candidates |",
           "|---|---|---:|---:|---:|---:|"]
    for role, info in manifest["splits"].items():
        out.append(f"| {role} | {', '.join(info['sources'])} | {info['rows']} | {info['families']} | "
                   f"{info['digit_masked_bodies']} | {info['contexts_without_candidates']} |")
    out += ["", "## Messages with at least 150 active words", "",
            "A message can contain multiple statuses. The last column counts actionable messages where all gold phrases fit at 8%.", "",
            "| File | Language | Eligible | With gold | No action | Completed | Withdrawn | Ambiguous | Irrelevant | Gold fits |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for role, info in manifest["splits"].items():
        for lang, c in info["by_language"].items():
            m = c["messages_by_status"]
            out.append(f"| {role} | {lang} | {c['eligible']} | {c['actionable']} | {c['no_action']} | "
                       f"{m['completed']} | {m['withdrawn']} | {m['ambiguous']} | {m['irrelevant']} | {c['gold_fits_8']} |")
    out += ["", "## Repeated patterns", "",
            "For eligible candidates, count how often the most common label in a group agrees with the annotation. "
            "The labels here are active versus all other statuses. Each group needs at least five observations. "
            "These are descriptive counts on the same rows, not prediction scores.", "",
            "| File | Grouping | Majority matches | Observations | Observations in single-label groups |",
            "|---|---|---:|---:|---:|"]
    for role, table in audit["cues"].items():
        for field, d in table["groups"].items():
            out.append(f"| {role} | {field} | {d['majority_hits']} | {d['observations']} | {d['pure_observations']} |")
    out += ["", "## Leakage and limits", "",
            "No source, family, ID, normalized active body, digit-masked word sequence or long candidate-free context "
            "crosses files. The validator removed all cross-generator matches at or above 0.75 Jaccard similarity "
            "on sets of four consecutive tokens. Related situations with different wording can escape these checks.", ""]
    for pair, info in audit["overlap"].items():
        s = info["phrase"]
        out.append(f"- {pair} has {s['shared_distinct']} shared normalized phrases. They cover {s['hits']} of "
                   f"{s['total']} candidates in the second file.")
    out += ["", "Each generator has its own topics and wording. Calibration reflects a single generator. "
            "Families come from authors. The comparison cannot establish the number of independent scenarios "
            "or confirm that every annotation is semantically correct. See [policy](POLICY.md), "
            "[counts and pins](manifest.json), [audit](audit.json) and [quarantine](quarantine.json).", ""]
    return "\n".join(out).encode()


def publish(data, output, keys=SOURCES, partial=False):
    if any((output/name).exists() for name in ("manifest.json", "fit.jsonl", "cal.jsonl", "dev.jsonl", "REPORT.md", "audit.json", "quarantine.json")):
        raise ValueError("already published")
    if shutil.disk_usage(output).free < 26 * 1024**3:
        raise ValueError("insufficient free space")
    tools = provenance()
    records, sources, missing, rejected = load(data, keys, partial)
    received = sum(d["lines"] for d in sources.values())
    valid = dict(rows=len(records), distinct_ids=len({r.data["id"] for r in records}),
                 unique_texts=len({r.data["text"] for r in records}), unique_active=len({r.body for r in records}))
    accepted, duplicates = deduplicate(records, rejected)
    if len(accepted) + len(rejected) != received:
        raise ValueError("unaccounted input rows")
    roles, attempts = split(accepted)
    audit = dict(valid_before_dedup=valid, duplicates=duplicates, quarantine_reasons=Counter(rejected.values()),
                 calibration_checks=attempts, overlap=cross_split(roles),
                 cues={role:cues(rows) for role,rows in roles.items()})
    for key, source in sources.items():
        rows = [r for r in accepted if r.key == key]
        source["accepted"] = describe(rows)
        source["quarantined"] = source["lines"] - len(rows)
    manifest = dict(provenance=tools, sources=sources, omitted=missing, received=received, accepted=len(accepted),
                    quarantined=len(rejected), splits={role:describe(rows) for role,rows in roles.items()})
    with tempfile.TemporaryDirectory(dir=output) as stage:
        tmp = Path(stage)
        for role, rows in roles.items():
            content = b"".join(r.raw + b"\n" for r in sorted(rows, key=lambda r: sha(r.raw)))
            (tmp/f"{role}.jsonl").write_bytes(content)
            manifest["splits"][role]["sha256"] = sha(content)
        reports = {"audit.json":render(audit), "quarantine.json":render(rejected), "REPORT.md":report(manifest, audit)}
        for name, content in reports.items():
            (tmp/name).write_bytes(content)
        manifest["reports"] = {k:sha(v) for k,v in reports.items()}
        payload = render(manifest)
        (tmp/"manifest.json").write_bytes(payload)
        for key, source in sources.items():
            _, current = pinned(data/key)
            if any(current[k] != source[k] for k in current):
                raise ValueError(f"{key} changed before publication")
        if tools != provenance():
            raise ValueError("tooling changed before publication")
        # No reader should accept a release until it has a matching manifest pin.
        for path in sorted(tmp.iterdir(), key=lambda p: p.name == "manifest.json"):
            os.link(path, output/path.name)
    return sha(payload)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true", help="omit sources without valid READY pins")
    args = parser.parse_args()
    print(publish(HERE.parent/"data", HERE, partial=args.partial))
