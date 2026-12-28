"""Build the synthetic ambiguity training shard locally. Python 3.10 or newer."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import tempfile
import unicodedata


ROOT = Path(__file__).resolve().parent
LANGS = ("en", "de", "fr", "it")
DAYS = (
    ("Monday", "Montag", "lundi", "lunedì"),
    ("Tuesday", "Dienstag", "mardi", "martedì"),
    ("Wednesday", "Mittwoch", "mercredi", "mercoledì"),
    ("Thursday", "Donnerstag", "jeudi", "giovedì"),
    ("Friday", "Freitag", "vendredi", "venerdì"),
    ("Saturday", "Samstag", "samedi", "sabato"),
)
STATUS = dict(a="active", c="completed", w="withdrawn", u="ambiguous", i="irrelevant")
WORDS = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
DATA = ROOT / "data.jsonl"
READY = ROOT / "READY"


def sections(name):
    parts = (ROOT / name).read_text(encoding="utf-8").split("# ")
    assert not parts[0].strip()
    for part in parts[1:]:
        heading, *lines = part.strip().splitlines()
        yield heading, [line for line in lines if line]


def record(family, lang, text, phrases, codes):
    candidates = []
    for phrase, code in zip(phrases, codes, strict=True):
        assert text.count(phrase) == 1, (text, phrase)
        start = text.index(phrase)
        candidates.append(dict(start=start, end=start + len(phrase),
                               text=phrase, status=STATUS[code]))
    spans = [dict(start=c["start"], end=c["end"], text=c["text"])
             for c in candidates if c["status"] == "active"]
    return dict(id="ambiguity-" + sha256(text.encode()).hexdigest()[:20],
                family_id="ambiguity-" + family, language=lang, split="train",
                text=text, spans=spans, candidates=candidates)


def single_requests():
    for header, lines in sections("singles.txt"):
        family, codes = header.split()
        assert len(codes) == 5 and codes.count("a") == 1
        for lang, line in zip(LANGS, lines, strict=True):
            first, second, *contexts = line.split("|")
            for context, code in zip(contexts, codes, strict=True):
                assert context.count("@") == 1
                for request in (first, second):
                    yield record(family, lang, context.replace("@", request),
                                 [request], code)


def pick(key, size):
    return int.from_bytes(sha256(key.encode()).digest()[:8], "big") % size


def layout(intro, detail, frame, ending, actions, key, short, genre):
    first, second = actions
    pair = (
        f"1. {first}.\n2. {second}.",
        f"1) {first}.\n2) {second}.",
        f"1. {first}.\n\n2. {second}.",
        f"{first}.\n{second}.",
        f"• {first}.\n• {second}.",
    )[pick(key + "list", 5)]
    if short:
        orders = ("pe", "ep", "ipe", "iep")
    else:
        # In the newsletter, keep personal notes outside the contributed story.
        orders = ("fidpe", "ifpde", "idfpe", "fpide", "idfep",
                  "fiepd", "idpfe", "fepid", "ifdep", "fidep", "pfeid", "ipdfe")
        if genre == "bulletin":
            orders = ("fidpe", "fipde", "fpide", "efidp", "efpid", "pfide")
    blocks = dict(i=intro, d=detail, f=frame, e=ending, p=pair)
    order = orders[pick(key + "order", len(orders))]
    return "\n\n".join(blocks[letter] for letter in order)


def double_requests():
    extra = dict(sections("details.txt"))
    frames = dict(sections("frames.txt"))
    outcomes = dict(sections("outcomes.txt"))
    assert frames.keys() == outcomes.keys()
    assert len(extra) == 25 and all(len(v) == 4 for v in extra.values())
    for family, lines in sections("cases.txt"):
        assert len(lines) == 4 and family in extra
        for genre, variants in outcomes.items():
            assert len(frames[genre]) == 16 and len(variants) == 14
            base = family + "/" + genre
            # Eight abstentions and a pair whose only change is the assignment.
            pair_at = 8 + 2 * pick(base + "pair", 3)
            for index in range(9):
                key = base + "/" + str(index)
                paired = index == 8
                short = index == 7 or (paired and pick(key + "short", 10) == 0)
                selected = variants[pair_at:pair_at + 2] if paired else [variants[index]]
                day = DAYS[pick(key + "day", len(DAYS))]
                quantity = 4 + pick(key + "count", 9)
                if family in ("invoices", "crates", "rentals"):
                    quantity *= 5
                frame = (index + pick(base + "frame", 4)) % 4
                for loc, (lang, line) in enumerate(zip(LANGS, lines)):
                    intro, detail, *actions = line.format(n=quantity, day=day[loc]).split("|")
                    if pick(key + "detail", 2):
                        detail += " " + extra[family][loc]
                    if pick(key + "reverse", 2):
                        actions.reverse()
                    group = []
                    for outcome in selected:
                        codes, *endings = outcome.split("|")
                        assert len(endings) == 4 and codes.count("a") == int(paired)
                        body = layout(intro, detail, frames[genre][4 * frame + loc],
                                      endings[loc], actions, key, short, genre)
                        group.append(record(family, lang, body, actions, codes))
                    if paired:
                        assert {r["spans"][0]["text"] for r in group} == set(actions)
                        assert all([c["text"] for c in r["candidates"]] == actions
                                   for r in group)
                    yield from group


def word_count(text):
    return len(WORDS.findall(re.sub(r"(?m)^[12][.)] ", "", text)))


def validate(rows):
    assert len(rows) == len({r["text"] for r in rows}) == len({r["id"] for r in rows}) == 5000
    assert len({" ".join(WORDS.findall(r["text"].casefold())) for r in rows}) == 5000
    assert Counter(r["language"] for r in rows) == {lang: 1250 for lang in LANGS}
    assert len({r["family_id"] for r in rows}) == 50
    sizes = Counter((r["family_id"], r["language"]) for r in rows)
    assert Counter(sizes.values()) == {40: 100, 10: 100}
    owners = {}
    for r in rows:
        assert r["split"] == "train"
        assert all(r[k].startswith("ambiguity-") for k in ("id", "family_id"))
        body = r["text"]
        assert body == unicodedata.normalize("NFC", body.strip())
        assert not set("<>{}@|").intersection(body) and "  " not in body
        end = 0
        active = []
        for candidate in r["candidates"]:
            start, stop = candidate["start"], candidate["end"]
            assert end <= start < stop <= len(body)
            assert body[start:stop] == candidate["text"] == candidate["text"].strip()
            assert candidate["status"] in STATUS.values()
            owner = owners.setdefault(candidate["text"], r["family_id"])
            assert owner == r["family_id"]
            if candidate["status"] == "active":
                active.append({k: v for k, v in candidate.items() if k != "status"})
            end = stop
        assert r["spans"] == active
    for lang in LANGS:
        subset = [r for r in rows if r["language"] == lang]
        counts = Counter(c["status"] for r in subset for c in r["candidates"])
        lengths = [word_count(r["text"]) for r in subset]
        long = sum(n > 150 for n in lengths)
        positive = [r for r in subset if r["spans"]]
        assert len(positive) == 250 and counts["active"] == 250
        assert long > len(subset) / 2
        print(lang, "min/median/max", min(lengths), median(lengths), max(lengths),
              ">150", long, "positive >150", sum(word_count(r["text"]) > 150
                                                  for r in positive), dict(counts))


def publish(path, payload):
    # Linking the completed temporary file keeps an existing destination intact.
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as temp:
        try:
            temp.write(payload)
            temp.flush()
            os.fsync(temp.fileno())
            os.link(temp.name, path)
        finally:
            Path(temp.name).unlink()


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled to validate the shard.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Write a new shard and READY once")
    args = parser.parse_args()
    rows = sorted([*double_requests(), *single_requests()], key=lambda r: r["id"])
    payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                      for r in rows).encode()
    validate([json.loads(line) for line in payload.splitlines()])
    digest = sha256(payload).hexdigest()
    marker = (digest + "\n").encode()
    print(len(rows), "rows,", len(payload), "bytes,", digest)
    if args.publish:
        if READY.exists() or DATA.exists() or not (ROOT / "REPORT.md").is_file():
            parser.error("Publishing requires REPORT.md and unused data.jsonl and READY paths.")
        publish(DATA, payload)
        assert DATA.read_bytes() == payload
        publish(READY, marker)
    if DATA.exists() or READY.exists():
        assert DATA.read_bytes() == payload and READY.read_bytes() == marker


if __name__ == "__main__":
    main()
