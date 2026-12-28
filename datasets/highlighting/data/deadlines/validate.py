"""Check the serialized training data, matched pairs and repeatability without writing files."""

import hashlib
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import generate

ROOT = Path(__file__).resolve().parent
LANGS = ("en", "de", "fr", "it")
STATES = {"active", "withdrawn", "completed", "irrelevant", "ambiguous"}
WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")


def check_ranges(record):
    text = record["text"]
    assert text.strip() == text and unicodedata.is_normalized("NFC", text)
    assert not any(sign in text for sign in ("<", ">", "@", "#", "%", "|", "{", "}", "…", "  "))
    for group in ("spans", "candidates"):
        end = 0
        for item in record[group]:
            fields = {"start", "end", "text"}
            if group == "candidates":
                fields.add("status")
                assert item["status"] in STATES
            assert item.keys() == fields
            assert type(item["start"]) is type(item["end"]) is int
            assert end <= item["start"] < item["end"] <= len(text)
            assert text[item["start"]:item["end"]] == item["text"] == item["text"].strip()
            assert text[item["end"]:].startswith((".", "?", " ?"))
            assert not item["text"].endswith((".", "?", "!"))
            assert item["text"][0].isupper()
            end = item["end"]
    active = [{k: c[k] for k in ("start", "end", "text")}
              for c in record["candidates"] if c["status"] == "active"]
    assert record["spans"] == active
    assert len({c["text"] for c in record["candidates"]}) == len(record["candidates"])


def validate():
    if not __debug__:
        raise SystemExit("Use Python without -O.")
    raw = (ROOT / "data.jsonl").read_bytes()
    assert raw.endswith(b"\n")
    data = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    assert len(data) == len({r["id"] for r in data}) == len({r["text"] for r in data}) == 5000
    assert len({re.sub(r"\s+", " ", r["text"].lower()) for r in data}) == 5000
    assert Counter(r["language"] for r in data) == {lang: 1250 for lang in LANGS}
    groups = defaultdict(dict)
    for record in data:
        assert record.keys() == {"id", "family_id", "language", "split", "text", "spans", "candidates"}
        family = record["family_id"]
        lang = record["language"]
        assert family.startswith("deadlines-") and record["split"] == "train"
        assert record["id"].startswith(f"{family}-{lang}-")
        slot = int(record["id"].split("-")[-1])
        groups[family, lang][slot] = record
        check_ranges(record)
    assert len(groups) == 50 * 4
    pairs = 0
    for (family, lang), batch in groups.items():
        assert set(batch) == set(range(25))
        for slot, record in batch.items():
            assert [c["status"] for c in record["candidates"]] == [
                c["status"] for c in groups[family, "en"][slot]["candidates"]]
        for slot in range(0, 12, 2):
            first, second = batch[slot], batch[slot + 1]
            a, b = first["candidates"], second["candidates"]
            assert len(a) == len(b) == 2
            assert first["text"] != second["text"]
            assert [c["text"] for c in a] == [c["text"] for c in b]
            assert [c["status"] for c in a] == [c["status"] for c in reversed(b)]
            assert a[0]["status"] != "active" == a[1]["status"]
            assert abs(len(first["text"]) - len(second["text"])) <= 12
            assert all(abs(x["start"] - y["start"]) <= 12 for x, y in zip(a, b))
            pairs += 1
    print("Matched pairs", pairs)
    for lang in LANGS:
        subset = [r for r in data if r["language"] == lang]
        lengths = [len(WORD.findall(r["text"])) for r in subset]
        counts = Counter(c["status"] for r in subset for c in r["candidates"])
        gold = Counter(len(r["spans"]) for r in subset)
        assert sum(n > 150 for n in lengths) >= len(subset) / 2 and counts.keys() == STATES
        print(lang, "words min, median, max", min(lengths), statistics.median(lengths), max(lengths))
        print("length <=74, 75-150, >150", sum(n < 75 for n in lengths),
              sum(75 <= n <= 150 for n in lengths), sum(n > 150 for n in lengths))
        print("candidate statuses", counts, "spans per row", gold)
    print("Distinct candidate strings", len({c["text"] for r in data for c in r["candidates"]}))
    print("Long, first active after 75%", sum(
        len(WORD.findall(r["text"])) > 150 and bool(r["spans"]) and
        r["spans"][0]["start"] > len(r["text"]) * .75 for r in data))
    assert b"".join(generate.encoded(generate.rows())) == raw
    sha = hashlib.sha256(raw).hexdigest()
    if (ROOT / "READY").exists():
        assert (ROOT / "READY").read_text().strip() == sha
    print("Reproduced SHA256", sha)


if __name__ == "__main__":
    validate()
