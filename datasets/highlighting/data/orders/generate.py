"""Rebuild the orders training shard using the four local language columns."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parent
LANGS = ("en", "de", "fr", "it")
ACTIVE, DONE, DROPPED, UNCLEAR, OTHER = "active", "completed", "withdrawn", "ambiguous", "irrelevant"
NOTICE_FORMS = (0, 1, 6, 7, 12, 13, 14, 16, 17, 19, 20, 21, 24, 26, 30, 33)
WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
DAYS = (
    ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"),
    ("Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag"),
    ("lundi", "mardi", "mercredi", "jeudi", "vendredi"),
    ("lunedì", "martedì", "mercoledì", "giovedì", "venerdì"),
)
MONTHS = (
    ("February", "March", "April", "June", "October", "November"),
    ("Februar", "März", "April", "Juni", "Oktober", "November"),
    ("février", "mars", "avril", "juin", "octobre", "novembre"),
    ("febbraio", "marzo", "aprile", "giugno", "ottobre", "novembre"),
)


def read_cases(filename, width):
    cases = {}
    for block in (ROOT / filename).read_text(encoding="utf8").strip().split("\n\n"):
        title, *lines = block.splitlines()
        assert title not in cases and len(lines) == 4, title
        rows = [line.split("|") for line in lines]
        assert all(len(row) == width and all(row) for row in rows), title
        for line in lines[1:]:
            assert sorted(re.findall(r"{\w+}", line)) == sorted(re.findall(r"{\w+}", lines[0])), title
        cases[title] = rows
    return cases


def phrases():
    result = [dict() for _ in LANGS]
    for line in (ROOT / "wording.txt").read_text(encoding="utf8").splitlines():
        name, *translations = line.split("|")
        assert len(translations) == 4 and name not in result[0]
        for target, translation in zip(result, translations):
            target[name] = translation
    return result


def fields(key, lang, previous=False):
    # All alternatives of a matched pair share the same order and dates.
    digest = sha256(key.encode()).digest()
    offset = int(previous)
    date = 12 + (digest[0] + offset * 5) % 16
    month = MONTHS[lang][digest[1] % 6]
    amount = 5 + (digest[2] + offset * 9) % 84
    cents = (0, 20, 50, 80)[digest[3] % 4]
    price = f"{amount},{cents:02d}"
    return dict(
        date=f"{date}. {month}" if lang == 1 else f"{date} {month}",
        sum="€" + price.replace(",", ".") if lang == 0 else price + " €",
        time=f"{10 + (digest[4] + offset * 2) % 9}:{digest[5] % 4 * 15:02d}",
        qty=3 + (digest[6] + offset) % 7,
        day=DAYS[lang][(digest[7] + offset) % 5],
        ref=f"{chr(65 + digest[8] % 26)}{chr(65 + digest[9] % 26)}-{int.from_bytes(digest[10:13], 'big') % 900000 + 100000}",
    )


@dataclass(frozen=True)
class Mark:
    phrase: str
    status: str


def render(parts):
    text = ""
    candidates = []
    for part in parts:
        if not part:
            continue
        if isinstance(part, str):
            text += part
            continue
        if isinstance(part, list):
            subtext, subcandidates = render(part)
            for c in subcandidates:
                candidates.append(dict(c, start=c["start"] + len(text), end=c["end"] + len(text)))
            text += subtext
            continue
        phrase = part.phrase.rstrip(" ?")
        end = len(text) + len(phrase)
        candidates.append(dict(start=len(text), end=end, text=phrase, status=part.status))
        text += part.phrase
        if not text.endswith("?"):
            text += "."
    return text, candidates


def paragraph(*parts):
    result = []
    for piece in parts:
        if piece:
            if result:
                result.append("\n\n")
            result.append(piece)
    return result


def paired(form, requests, w, intro, middle, more):
    group, side = divmod(form, 2)
    other = (DROPPED, DONE, OTHER, DROPPED, DONE, OTHER)[group]
    a, b = [Mark(value, ACTIVE if side == i else other) for i, value in enumerate(requests)]
    suffix = str(side + 1)
    if group == 0:
        return paragraph(intro, middle, [w["list"], "\n1. ", a, "\n2. ", b], more, w["after" + suffix])
    if group == 1:
        return paragraph(intro, [w["before" + suffix], "\nA. ", a, "\nB. ", b], middle, more)
    if group == 2:
        return paragraph(intro, middle, [w["left"], "\n", a, "\n\n", w["right"], "\n", b], w["paper" + suffix], more)
    if group == 3:
        return paragraph(intro, [w["morning"], "\n", a], middle, more, [w["noon"], "\n", b], w["time" + suffix])
    if group == 4:
        first, second = ((w["pending"], w["done"]) if side == 0 else (w["done"], w["pending"]))
        return paragraph(intro, middle, more, w["notes"], [a, " ", first], [b, " ", second])
    return paragraph(intro, middle, more, w["one" + suffix], [a, "\n", b])


def message(family, lang, raw, form, w):
    _, name = family.split()
    seed = f"{name}/{form // 2 if form < 12 else form}"
    digest = sha256(seed.encode()).digest()
    if digest[15] % 2:
        w = w | {k.removesuffix("_alt"): v for k, v in w.items() if k.endswith("_alt")}
    values = fields(seed, lang)
    intro, middle, a, b, fact, question, request, *detail = [s.format(**values) for s in raw]
    more = detail[0] if detail else ""
    if detail and digest[17] % 2:
        intro = detail[1]
    pick = digest[14]
    if form in (12, 14, 17) and digest[16] % 2:
        more = ""
    if form < 12:
        pairs = ((a, b), (question, request), (request, a), (b, question), (question, a), (b, request))
        pair = pairs[form // 2]
        return paired(form, pair if pick % 2 else pair[::-1], w, intro, middle, more)

    old_fact = raw[4].format(**fields(seed, lang, previous=True))
    assert old_fact != fact
    x, y = (a, b) if pick % 2 else (b, a)
    live, ask, info = Mark(x, ACTIVE), Mark(question, ACTIVE), Mark(fact, ACTIVE)
    alt = Mark(request, ACTIVE)
    prior = [w["record"], " ", Mark(y, DROPPED), " ", w["drop"]]
    answered = [Mark(question, DONE), " ", w["settled"]]
    correction = [w["old"], " ", Mark(old_fact, DROPPED), " ", w["changed"], " ", info]
    if form == 25 or (form == 13 and pick % 2):
        correction = [w["current"], " ", info, " ", w["wrong"], " ", Mark(old_fact, DROPPED)]
    lead = paragraph(intro, middle)
    body = paragraph(lead, more)
    layouts = {
        12: paragraph(intro, live, middle, more, info),
        13: paragraph(body, correction),
        14: paragraph(intro, info, middle, more, [w["missing"], " ", ask]),
        15: paragraph(lead, prior, more, [w["forgot"], " ", alt]),
        16: paragraph(intro, middle, [w["record"], "\n", Mark(x, DONE), "\n", Mark(y, DONE)], more, w["bothdone"]),
        17: paragraph(body, [w["forgot"], " ", live]),
        18: paragraph([info, " ", w["valid"]], intro, middle, more, answered),
        19: paragraph(intro, [w["list"], "\n", Mark(a, DROPPED), "\n", Mark(b, DROPPED)], w["bothdrop"], middle, more),
        20: paragraph(lead, live, more, [w["superseded"], "\n", Mark(y, DROPPED)]),
        21: paragraph(intro, [w["doubt"], "\n", Mark(fact, UNCLEAR)], middle, more, alt),
        22: paragraph(intro, [w["record"], " ", Mark(request, UNCLEAR), " ", w["uncertain"]], middle, more),
        23: paragraph([ask, " ", w["stand"]], intro, middle, more, [w["example"], " ", Mark(y, OTHER)]),
        24: paragraph(intro, middle, [Mark(y, DROPPED), " ", w["retired"]], more, info),
        25: paragraph(lead, correction, more, live),
        26: paragraph(intro, [w["bothmaybe"], "\n", Mark(request, UNCLEAR), "\n", Mark(x, UNCLEAR)], middle, more),
        27: paragraph(lead, [w["missing"], " ", ask], more, [w["record"], " ", Mark(request, DONE), " ", w["complete"]]),
        28: paragraph(lead, [w["list"], "\n", live, "\n", Mark(y, ACTIVE)], more),
        29: paragraph(lead, more, [answered, " ", w["forgot"], " ", live]),
        30: paragraph(intro, alt),
        31: paragraph(lead, prior, ask),
        32: paragraph(intro, info),
        33: paragraph(lead, live, [w["copy"], " ", Mark(request, OTHER)]),
    }
    return layouts[form]


def build():
    cases = read_cases("cases.txt", 5)
    details = read_cases("details.txt", 3)
    openings = read_cases("openings.txt", 1)
    assert details.keys() == openings.keys()
    notices = read_cases("notices.txt", 7)
    assert len(cases) == len(details) == len(notices) == 25
    assert len({key.split()[1] for key in cases | notices}) == 50
    for name, rows in cases.items():
        key = name.split()[1]
        for row, (context, question, request), (opening,) in zip(rows, details[key], openings[key]):
            row.extend([question, request, context, opening])
    words = phrases()
    for family, local in (cases | notices).items():
        family_id = "orders-" + family.replace(" ", "-")
        for i, language in enumerate(LANGS):
            for form in range(34) if family in cases else NOTICE_FORMS:
                text, candidates = render(message(family, i, local[i], form, words[i]))
                key = f"{family}/{language}/{form}".encode()
                yield dict(id="orders-" + sha256(key).hexdigest()[:20], family_id=family_id,
                           language=language, split="train", text=text, candidates=candidates,
                           spans=[{k: c[k] for k in ("start", "end", "text")}
                                  for c in candidates if c["status"] == ACTIVE]), form


def validate(rows, forms):
    assert len(rows) == len({r["id"] for r in rows}) == len({r["text"] for r in rows}) == 5000
    assert len({re.sub(r"[A-Z]{2}-[0-9]{6}", "REF", r["text"]) for r in rows}) == 5000
    assert Counter(r["language"] for r in rows) == dict.fromkeys(LANGS, 1250)
    by_family = defaultdict(Counter)
    pairs = defaultdict(list)
    totals = Counter()
    labels = Counter()
    long_counts = Counter()
    family_counts = defaultdict(set)
    per_topic = Counter()
    vocabulary = defaultdict(set)
    for r in rows:
        assert r["split"] == "train" and r["id"].startswith("orders-")
        family, lang, text = r["family_id"], r["language"], r["text"]
        assert family.startswith("orders-") and re.fullmatch(r"orders-[a-z]+-[a-z]+", family)
        topic = family.split("-")[1]
        family_counts[topic].add(family)
        per_topic[topic] += 1
        by_family[family][lang] += 1
        assert text and text == text.strip() == unicodedata.normalize("NFC", text)
        assert not any(c in text for c in "<>{}|\r\t") and "  " not in text and "\n\n\n" not in text
        size = len(WORD.findall(text))
        if size > 150:
            long_counts[lang] += 1
        totals["over_150_whitespace"] += int(len(text.split()) > 150)
        totals["at_least_150"] += int(size >= 150)
        totals["under_75"] += int(size < 75)
        spans, candidates = r["spans"], r["candidates"]
        assert candidates
        for items, keys in [(spans, {"start", "end", "text"}), (candidates, {"start", "end", "text", "status"})]:
            prev = 0
            for item in items:
                assert set(item) == keys
                a, b, snippet = item["start"], item["end"], item["text"]
                assert type(a) is type(b) is int and prev <= a < b <= len(text)
                assert text[a:b] == snippet == snippet.strip()
                assert (not a or text[a-1].isspace()) and text[b:].lstrip().startswith((".", "?"))
                assert not unicodedata.combining(text[a]) and not unicodedata.combining(text[b])
                prev = b
        assert all(c["status"] in (ACTIVE, DROPPED, DONE, UNCLEAR, OTHER) for c in candidates)
        labels.update(c["status"] for c in candidates)
        vocabulary[lang].update(c["text"] for c in candidates)
        assert [(c["start"], c["end"], c["text"]) for c in candidates if c["status"] == ACTIVE] == [
            (s["start"], s["end"], s["text"]) for s in spans]
        totals["gold"] += len(spans)
        totals[f"gold_{len(spans)}"] += 1
        if len(spans) == 1 and len(candidates) == 2:
            totals["active_first" if candidates[0]["status"] == ACTIVE else "active_last"] += 1
        if spans and any(s["start"] >= len(text) * .75 for s in spans):
            totals["late"] += 1
        form = forms[r["id"]]
        if form < 12:
            pairs[(family, lang, form // 2)].append(r)
        if form in (13, 25):
            assert candidates[0]["text"] != candidates[1]["text"]
            assert {c["status"] for c in candidates[:2]} == {ACTIVE, DROPPED}
            totals["correction"] += 1
    assert sum(long_counts.values()) >= 2500 and totals["over_150_whitespace"] >= 2500
    assert set(labels) == {ACTIVE, DONE, DROPPED, UNCLEAR, OTHER}
    assert len(by_family) == 50 and len(pairs) == 800
    assert Counter(tuple(f[l] for l in LANGS) for f in by_family.values()) == {(34,) * 4: 25, (16,) * 4: 25}
    for members in pairs.values():
        assert len(members) == 2
        a, b = members
        x, y = a["candidates"], b["candidates"]
        assert len(x) == len(y) == 2 and len(a["spans"]) == len(b["spans"]) == 1
        assert [c["text"] for c in x] == [c["text"] for c in y] and x[0]["text"] != x[1]["text"]
        assert [c["status"] for c in x] == [c["status"] for c in reversed(y)]
        assert a["spans"][0]["text"] != b["spans"][0]["text"]
        drift = max(abs(c["start"] - d["start"]) for c, d in zip(x, y))
        totals["max_offset_difference"] = max(totals["max_offset_difference"], drift)
        totals["max_length_difference"] = max(totals["max_length_difference"], abs(len(a["text"]) - len(b["text"])))
        totals["same_offsets"] += int(drift == 0)
    assert totals["max_offset_difference"] <= 48 and totals["max_length_difference"] <= 48
    return {
        "rows": len(rows), "families": len(by_family), "pairs": len(pairs),
        "longer_than_150": dict(long_counts), "statuses": dict(labels), "counts": dict(totals),
        "distinct_candidate_phrases": {k: len(v) for k, v in vocabulary.items()},
        "families_per_topic": {k: len(v) for k, v in family_counts.items()},
        "rows_per_topic": dict(per_topic),
    }


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="Build the JSONL before publication")
    action.add_argument("--seal", action="store_true", help="Verify the published data and write READY once")
    action.add_argument("--check", action="store_true", help="Rebuild in memory and compare with disk")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without Python optimization to enable validation.")
    ready = ROOT / "READY"
    destination = ROOT / "data.jsonl"
    if ready.exists() and (args.write or args.seal):
        raise SystemExit("READY exists. Only --check is available.")
    records = sorted(build(), key=lambda entry: entry[0]["id"])
    forms = {row["id"]: form for row, form in records}
    serialized = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                         for row, _ in records).encode("utf8")
    checksum = sha256(serialized).hexdigest()
    if args.write:
        assert not destination.exists(), "Preserve the existing file"
        validate([json.loads(line) for line in serialized.splitlines()], forms)
        atomic_write(destination, serialized)
    data = destination.read_bytes()
    assert data == serialized, "Stored JSONL differs from deterministic rebuild"
    report = validate([json.loads(line) for line in data.splitlines()], forms)
    print(json.dumps(report, indent=2))
    print(checksum)
    if ready.exists():
        assert ready.read_text().strip() == checksum
    if args.seal:
        assert checksum in (ROOT / "REPORT.md").read_text(encoding="utf8")
        atomic_write(ready, (checksum + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
