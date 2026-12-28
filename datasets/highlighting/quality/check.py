"""Verify published rows against original lines, role membership and recorded digests."""
import json
import sys

from audit import split
from publish import provenance
from records import HERE, parse, pinned, sha


def check(output, data, digest):
    payload = (output/"manifest.json").read_bytes()
    if sha(payload) != digest:
        raise ValueError("manifest mismatch")
    manifest = json.loads(payload)
    if provenance() != manifest["provenance"]:
        raise ValueError("provenance mismatch")
    for name, expected in manifest["reports"].items():
        if sha((output/name).read_bytes()) != expected:
            raise ValueError(name)
    rejected = json.loads((output/"quarantine.json").read_bytes())
    rows = []
    for key, source in manifest["sources"].items():
        blob, pins = pinned(data/key)
        if any(source[k] != v for k, v in pins.items()):
            raise ValueError(key)
        rows.extend(parse(raw, key, i) for i, raw in enumerate(blob.splitlines(), 1)
                    if f"{key}:{i}" not in rejected)
    if len(rows) != manifest["accepted"] or len(rejected) + len(rows) != manifest["received"]:
        raise ValueError("unaccounted rows")
    seen = set()
    for role, records in split(rows)[0].items():
        info = manifest["splits"][role]
        content = (output/f"{role}.jsonl").read_bytes()
        if sha(content) != info["sha256"] or len(records) != info["rows"]:
            raise ValueError(role)
        if sorted(content.splitlines()) != sorted(r.raw for r in records):
            raise ValueError("unexpected original row")
        families = {r.family for r in records}
        if seen & families:
            raise ValueError("family overlap")
        seen |= families


if __name__ == "__main__":
    check(HERE, HERE.parent / "data", sys.argv[1])
    print("Verified pins, original rows, assignments and family isolation.")
