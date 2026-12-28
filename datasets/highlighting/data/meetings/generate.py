"""Build the private meetings shard from the four-language source files."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LANGUAGES = ("en", "de", "fr", "it")
DAYS = {
    "en": "Monday Tuesday Wednesday Thursday Friday",
    "de": "Montag Dienstag Mittwoch Donnerstag Freitag",
    "fr": "lundi mardi mercredi jeudi vendredi",
    "it": "lunedì martedì mercoledì giovedì venerdì",
}
DEADLINES = {
    "en": ("by noon", "by the end of the day", "before lunch", "by tomorrow morning", "before you leave today"),
    "de": ("bis Mittag", "bis Feierabend", "vor dem Mittagessen", "bis morgen früh", "heute vor Feierabend"),
    "fr": ("avant midi", "d’ici ce soir", "avant le déjeuner", "d’ici demain matin", "avant de partir ce soir"),
    "it": ("entro mezzogiorno", "entro stasera", "prima di pranzo", "entro domattina", "prima di uscire oggi"),
}
# Mondays in 2027. A correction can move the date while keeping the time.
WEEKS = ((8, "March", "März", "mars", "marzo"), (17, "May", "Mai", "mai", "maggio"),
         (14, "June", "Juni", "juin", "giugno"), (6, "September", "September", "septembre", "settembre"))
TIMES = ("09:15", "10:30", "11:45", "13:15", "14:30", "15:45", "16:15", "17:30")
NUMBERS = {
    "accounts": (15, 20, 25, 30, 45),
    "workshop": (12, 16, 18, 20, 24),
    "mentoring": (5, 10, 15, 20, 25),
    "bookings": (5, 10, 15, 20, 25),
    "tasting": (8, 10, 12, 15, 20),
    "remote": (8, 10, 12, 16, 20),
    "lease": (15, 20, 30, 40, 45),
    "catering": (10, 15, 20, 25, 30),
    "rota": (5, 10, 15, 20, 25),
    "interpreters": (5, 10, 15, 20, 25),
    "interviews": (10, 15, 20, 25, 30),
}
DEFAULT_NUMBERS = (3, 4, 5, 6, 8)
# Ordered pairs cover both directions for each combination of the four requests.
ORDERS = tuple((a, b) for a in range(4) for b in range(4) if a != b)
ALTERNATIVE = re.compile(r"\[([^|\]]+)\|([^\]]+)\]")
FIELD = re.compile(r"\{([pqabcfg])\}")


def blocks(filename):
    groups = {}
    for line in (ROOT / filename).read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            key = line[2:]
            assert key not in groups
            groups[key] = []
        elif line:
            groups[key].append(line)
    return {key: dict(zip(LANGUAGES, lines, strict=True)) for key, lines in groups.items()}


def fields(family, lang, i, j, name, primary, secondary, discussion):
    p, first, second, main_fact = primary[lang].split("|")
    q, third, fourth, other_fact = secondary[lang].split("|")
    more_p, more_q = discussion[lang].split("|")
    # Vary which observations the sender includes, keeping paired bodies aligned.
    if (i + j) % 3 != 0:
        p += " " + more_p
    if (i + j) % 3 != 1:
        q += " " + more_q
    requests = (first, second, third, fourth)
    a, b = ORDERS[(i + 5 * j) % len(ORDERS)]
    fact = (main_fact, other_fact)[(i + j) % 2]
    if name in ("two", "decision", "closed"):
        a, b = (i % 2, 2 + (i // 2) % 2)
    if name == "context":
        a = i % 2
    if name == "simple":
        a = (i + 2) % 4
    c = next(k for k in range(4) if k not in (a, b))
    numbers = NUMBERS.get(family, DEFAULT_NUMBERS)
    fees = (120, 150, 180, 210, 240) if family == "exhibition" else (24, 28, 32, 36, 42)
    days = DAYS[lang].split()
    weekday = (i * 2 + j) % 5
    week = WEEKS[(i + j) % len(WEEKS)]
    month = week[1 + LANGUAGES.index(lang)]

    def fill(pattern, offset=0, change=False):
        day = days[weekday]
        move_date = change and "{day}" in pattern and name in ("diary", "correction")
        if pattern == fact and name in ("diary", "correction", "confirmation", "agenda", "brief"):
            d = (weekday + 2 * move_date) % 5
            number = week[0] + d
            day = f"{days[d]}, {number}. {month}" if lang == "de" else f"{days[d]} {number} {month}"
        h = (i * 3 + j * 5 + (3 if change and not move_date else 0)) % len(TIMES)
        time = TIMES[h].replace(":", " h ") if lang == "fr" else TIMES[h]
        n = numbers[(i + 2 * j + offset + int(change and "{time}" not in pattern)) % len(numbers)]
        return pattern.format(
            day=day,
            time=time,
            n=n,
            by=DEADLINES[lang][(i + 3 * j) % 5],
            amount=fees[(2 * i + 3 * j) % len(fees)],
        )

    return {
        "p": p, "q": q,
        "a": fill(requests[a], 1), "b": fill(requests[b], 2), "c": fill(requests[c], 3),
        "f": fill(fact), "g": fill(fact, change=True),
    }


def render(pattern, values, labels, swap):
    pattern = ALTERNATIVE.sub(lambda m: m[1 + swap], pattern)
    pieces = FIELD.split(pattern.replace(" / ", "\n\n").replace(" + ", "\n"))
    text = pieces[0]
    candidates = []
    for key, after in zip(pieces[1::2], pieces[2::2], strict=True):
        phrase = values[key]
        if key in labels:
            start = len(text)
            body = phrase.removesuffix("?").rstrip()
            candidates.append(dict(start=start, end=start + len(body), text=body, status=labels[key]))
            if not phrase.endswith("?"):
                phrase += "."
        text += phrase + after
    assert len(candidates) == len(labels)
    spans = [{k: item[k] for k in ("start", "end", "text")} for item in candidates if item["status"] == "active"]
    return text, spans, candidates


def rows():
    situations = blocks("situations.txt")
    details = blocks("details.txt")
    discussion = blocks("discussion.txt")
    flows = blocks("flows.txt")
    assert len(situations) == 25 and situations.keys() == details.keys() == discussion.keys()
    for i, (family, primary) in enumerate(situations.items()):
        for lang in LANGUAGES:
            number = 0
            for j, (header, versions) in enumerate(flows.items()):
                name, *tokens = header.split()
                labels = dict(token.split(":") for token in tokens)
                values = fields(family, lang, i, j, name, primary, details[family], discussion[family])
                paired = bool(ALTERNATIVE.search(versions[lang]))
                for swap in range(1 + paired):
                    if swap:
                        assert len(labels) == 2 and len(set(labels.values())) == 2
                        labels = dict(zip(labels, reversed(labels.values())))
                    text, spans, candidates = render(versions[lang], values, labels, swap)
                    number += 1
                    yield dict(
                        id=f"meetings-{i + 1:02d}-{lang}-{number:02d}",
                        family_id="meetings-" + family,
                        language=lang, split="train", text=text, spans=spans, candidates=candidates,
                    )
            assert number == 50


def data_bytes():
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows()).encode()


def write_data():
    if (ROOT / "READY").exists():
        raise SystemExit("The shard is sealed.")
    data = data_bytes()
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, ROOT / "data.jsonl")
    print(hashlib.sha256(data).hexdigest(), len(data), "bytes")


if __name__ == "__main__":
    write_data()
