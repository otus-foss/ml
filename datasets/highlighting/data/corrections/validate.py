"""Read back every line and check the corpus and paired interventions locally."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import re
from statistics import median
import unicodedata

from generate import LANGUAGES, ROOT, STATUSES, pairs

WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
STATUS = set(STATUSES.values())
CHANGED_ACTION = {"call", "erratum", "slip", "margins", "swap"}
ACTION_SWITCH = CHANGED_ACTION | {"minutes", "done", "notebook", "pending", "sample", "handoff", "budget", "keep"}
FACT_SWITCH = {"correction", "versions", "order", "example", "late", "unchanged"}


def check_row(row):
    assert set(row) == {"id", "family_id", "split", "language", "text", "spans", "candidates"}
    assert row["split"] == "train" and row["language"] in LANGUAGES
    assert row["id"].startswith("corrections-") and row["family_id"].startswith("corrections-")
    text = row["text"]
    assert text.strip() == text and text == unicodedata.normalize("NFC", text)
    assert not re.search(r"[<>{}\[\]|~^@]|\n{3,}|  |\ufffd", text)
    assert all(line == line.strip() for line in text.splitlines())
    expected = []
    assert 2 <= len(row["candidates"]) <= 3
    for field in ("spans", "candidates"):
        last = 0
        for mark in row[field]:
            start, end, phrase = mark["start"], mark["end"], mark["text"]
            assert type(start) is type(end) is int
            assert last <= start < end <= len(text)
            assert text[start:end] == phrase == phrase.strip()
            assert not unicodedata.combining(text[start])
            assert end == len(text) or not unicodedata.combining(text[end])
            assert len(WORD.findall(phrase)) >= 3 and "\n" not in phrase
            last = end
            if field == "candidates":
                assert set(mark) == {"text", "start", "end", "status"}
                assert mark["status"] in STATUS
                if mark["status"] == "active":
                    expected.append({"text": phrase, "start": start, "end": end})
    assert expected == row["spans"]


def check_pairs(rows):
    counts = Counter()
    seen = set()
    max_shift = 0
    for name, expected in pairs():
        left, right = (rows[item["id"]] for item in expected)
        assert [left, right] == expected
        assert left["text"] != right["text"]
        assert left["family_id"] == right["family_id"] and left["language"] == right["language"]
        seen.update([left["id"], right["id"]])
        a, b = left["candidates"], right["candidates"]
        assert [c["text"] for c in a] == [c["text"] for c in b]
        assert [c["status"] for c in a] != [c["status"] for c in b]
        counts["total"] += 1
        if name in ACTION_SWITCH | FACT_SWITCH:
            switch = [i for i in range(len(a)) if (a[i]["status"] == "active") != (b[i]["status"] == "active")]
            assert len(switch) == 2 and sum(a[i]["status"] == "active" for i in switch) == 1
            assert abs(len(left["text"]) - len(right["text"])) < 50
            shift = max(abs(a[i]["start"] - b[i]["start"]) for i in switch)
            assert shift < 50
            max_shift = max(max_shift, shift)
            counts["action swaps" if name in ACTION_SWITCH else "fact swaps"] += 1
            if name in CHANGED_ACTION:
                counts["one action qualifier"] += 1
            if all(a[i]["start"] == b[i]["start"] for i in switch):
                counts["fixed offsets"] += 1
    assert seen == rows.keys() and counts["total"] == 2500
    print("largest change in switched offsets", max_shift)
    return counts


def validate():
    data = (ROOT / "data.jsonl").read_bytes()
    digest = sha256(data).hexdigest()
    if (ROOT / "READY").exists():
        assert (ROOT / "READY").read_text().strip() == digest
    rows, texts = {}, set()
    groups, statuses, positions, gold = Counter(), Counter(), Counter(), Counter()
    words, vocabulary = defaultdict(list), defaultdict(set)
    empty_long = 0
    coverage = Counter()
    for line in data.splitlines():
        row = json.loads(line)
        check_row(row)
        assert row["id"] not in rows and row["text"] not in texts
        rows[row["id"]] = row
        texts.add(row["text"])
        lang = row["language"]
        groups[row["family_id"], lang] += 1
        n = len(WORD.findall(row["text"]))
        words[lang].append(n)
        gold[len(row["spans"])] += 1
        coverage["starts in final 15 percent"] += sum(
            span["start"] >= len(row["text"]) * 0.85 for span in row["spans"]
        )
        if n >= 150:
            coverage["at least 150 words"] += 1
            sizes = [len(WORD.findall(s["text"])) for s in row["spans"]]
            budget = n * 8 // 100
            coverage["one phrase exceeds budget"] += int(any(size > budget for size in sizes))
            coverage["combined exceeds budget"] += int(sum(sizes) > budget)
        empty_long += int(n > 150 and not row["spans"])
        for i, item in enumerate(row["candidates"], 1):
            statuses[item["status"]] += 1
            active = item["status"] == "active"
            positions[i, active] += 1
            vocabulary[item["text"]].add(active)
    assert len(rows) == 5000 and len(groups) == 100 and set(groups.values()) == {50}
    assert len({key[0] for key in groups}) == 25 and set(statuses) == STATUS
    assert all(states == {True, False} for states in vocabulary.values())
    print("rows", len(rows), "families", len(groups) // 4, "phrases", len(vocabulary))
    print("status", statuses, "active by position", positions)
    print("gold spans per row", gold, "empty long", empty_long)
    print("length and budget", coverage)
    print("pairs", check_pairs(rows))
    for lang in (*LANGUAGES, "total"):
        lengths = words[lang] if lang != "total" else [n for ns in words.values() for n in ns]
        over = sum(n > 150 for n in lengths)
        assert len(lengths) == (1250 if lang != "total" else 5000) and over > len(lengths) / 2
        print(lang, "rows", len(lengths), "min/median/max", min(lengths), median(lengths),
              max(lengths), "above 150", over, "under 75", sum(n < 75 for n in lengths))
    print("sha256", digest)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    validate()
