"""Validate saved JSONL, matched pairs and deterministic regeneration offline."""

import hashlib
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from datetime import date

from generate import DAYS, LANGUAGES, ROOT, WEEKS, data_bytes

WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
EXPECTED = {"active", "withdrawn", "completed", "ambiguous", "irrelevant"}
KEYS = {"id", "family_id", "language", "split", "text", "spans", "candidates"}


def check_ranges(body, ranges, candidate=False):
    last = 0
    for item in ranges:
        assert set(item) == ({"start", "end", "text", "status"} if candidate else {"start", "end", "text"})
        start, end = item["start"], item["end"]
        assert type(start) is int and type(end) is int
        assert last <= start < end <= len(body)
        assert item["text"] == body[start:end] == item["text"].strip()
        assert body[start].isalpha()
        assert not unicodedata.combining(body[start])
        assert start == 0 or body[start - 1].isspace()
        assert body[end:].startswith((".", "?", " ?"))
        assert "\n" not in item["text"]
        if candidate:
            assert item["status"] in EXPECTED
        last = end


def check_pair(left, right):
    a = left["candidates"]
    b = right["candidates"]
    assert len(a) == len(b) == 2
    assert [c["text"] for c in a] == [c["text"] for c in b]
    assert [c["status"] for c in a] == [c["status"] for c in reversed(b)]
    assert len(left["spans"]) == len(right["spans"]) == 1
    assert left["spans"][0]["text"] != right["spans"][0]["text"]
    assert abs(len(left["text"]) - len(right["text"])) < 24
    assert max(abs(x["start"] - y["start"]) for x, y in zip(a, b)) < 24


def validate_calendar():
    for week, month in zip(WEEKS, (3, 5, 6, 9), strict=True):
        for offset in range(5):
            assert date(2027, month, week[0] + offset).weekday() == offset
    for lang in LANGUAGES:
        assert len(DAYS[lang].split()) == 5


def validate():
    validate_calendar()
    data = (ROOT / "data.jsonl").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert data.endswith(b"\n") and not data.startswith(b"\xef\xbb\xbf")
    rows = [json.loads(line) for line in data.decode().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == len({r["text"] for r in rows}) == 5000
    assert len({" ".join(r["text"].casefold().split()) for r in rows}) == 5000
    languages = Counter(row["language"] for row in rows)
    assert languages == dict.fromkeys(("en", "de", "fr", "it"), 1250)
    families = Counter(row["family_id"] for row in rows)
    assert len(families) == 25 and set(families.values()) == {200}
    groups = defaultdict(list)
    statuses = Counter()
    widths = defaultdict(list)
    active_positions = Counter()
    phrases = defaultdict(set)
    counts = Counter()
    for row in rows:
        assert set(row) == KEYS and row["split"] == "train"
        assert row["id"].startswith("meetings-") and row["family_id"].startswith("meetings-")
        text = row["text"]
        assert text == text.strip() == unicodedata.normalize("NFC", text)
        assert not re.search(r"[<>{}\[\]|]|\s[+/]\s|  |\r|\t", text)
        lang = row["language"]
        groups[(row["family_id"], lang)].append(row)
        # Line numbers and list letters are layout, not meaningful words.
        content = re.sub(r"(?m)^[12AB]\. ", "", text)
        widths[lang].append(len(WORD.findall(content)))
        check_ranges(text, row["spans"])
        check_ranges(text, row["candidates"], True)
        assert len({x["text"] for x in row["candidates"]}) == len(row["candidates"])
        expected = []
        for candidate in row["candidates"]:
            item = candidate.copy()
            status = item.pop("status")
            statuses[status] += 1
            phrases[candidate["text"]].add(status)
            assert text.count(item["text"]) == 1
            if status == "active":
                expected.append(item)
                active_positions[min(3, 4 * item["start"] // len(text))] += 1
        assert row["spans"] == expected
        counts[len(expected)] += 1

    for group in groups.values():
        assert len(group) == 50
        for index in range(0, 28, 2):
            check_pair(group[index], group[index + 1])
    assert len(groups) == 100 and statuses.keys() == EXPECTED
    assert counts[0] and counts[2]
    assert data_bytes() == data
    ready = ROOT / "READY"
    if ready.exists():
        assert ready.read_text().strip() == digest
    for language, words in widths.items():
        long = sum(w > 150 for w in words)
        assert long >= 625
        print(language, len(words), "min", min(words), "median", statistics.median(words),
              "max", max(words), ">150", long, ">=150", sum(w >= 150 for w in words),
              "<75", sum(w < 75 for w in words))
    print("gold counts", counts, "candidate counts", statuses)
    print("active starts by quarter", sorted(active_positions.items()))
    print("distinct candidate phrases", len(phrases), "both active and inactive",
          sum("active" in s and len(s) > 1 for s in phrases.values()))
    print("matched pairs", 14 * len(groups))
    print("late starts in long messages", sum(
        any(len(WORD.findall(row["text"][:span["start"]])) >= 150 for span in row["spans"])
        for row in rows))
    print("SHA256", digest)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without optimization so assertions execute.")
    validate()
