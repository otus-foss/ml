"""Regenerate the private community training shard with Python's standard library."""

import argparse
import hashlib
import itertools
import json
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from unicodedata import normalize

ROOT = Path(__file__).resolve().parent
DAYS = {
    "en": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday",
    "de": "Montag Dienstag Mittwoch Donnerstag Freitag Samstag Sonntag",
    "fr": "lundi mardi mercredi jeudi vendredi samedi dimanche",
    "it": "lunedì martedì mercoledì giovedì venerdì sabato domenica",
}
SCHOOL = {"museum", "library", "play", "conferences", "lunch", "weather"}
STATES = {"active", "completed", "withdrawn", "irrelevant", "ambiguous"}
WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
SEED = "community-20261228-1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sections(filename):
    result = {}
    for group in (ROOT / filename).read_text(encoding="utf8").split("# "):
        if not group:
            continue
        key, *translations = group.strip().splitlines()
        require(key not in result, key)
        result[key] = dict(zip(DAYS, translations, strict=True))
    return result


FIRST = sections("scenarios.txt")
SECOND = sections("context.txt")
QUESTIONS = sections("questions.txt")
FRAMES = sections("framing.txt")
PARENTS = FRAMES | sections("families.txt")
require(FIRST.keys() == SECOND.keys() == QUESTIONS.keys() and len(FIRST) == 25, "scenario inventory")


@dataclass(frozen=True)
class Mark:
    phrase: str
    status: str = "active"
    ending: str = "."


def compose(family, lang, paragraphs):
    body = ""
    candidates = []
    for paragraph in paragraphs:
        if not paragraph:
            continue
        if body:
            body += "\n\n"
        for i, piece in enumerate(paragraph):
            if i:
                body += " "
            if isinstance(piece, Mark):
                start = len(body)
                body += piece.phrase
                candidates.append(dict(start=start, end=len(body), text=piece.phrase, status=piece.status))
                body += piece.ending
            else:
                body += piece
    return {
        "id": "community-" + hashlib.sha256(body.encode()).hexdigest()[:20],
        "family_id": "community-" + family,
        "language": lang,
        "split": "train",
        "text": body,
        "spans": [without_status(c) for c in candidates if c["status"] == "active"],
        "candidates": candidates,
    }


def without_status(candidate):
    return {k: candidate[k] for k in ("start", "end", "text")}


def values(rng, family, lang):
    days = DAYS[lang].split()
    day = rng.choice(days[:5] if family in SCHOOL else days)
    nextday = days[(days.index(day) + 1) % len(days)]
    hour = rng.choice([14, 15, 16, 17, 18])
    if family in {"pantry", "trail", "away", "relay", "stalls", "rowing"}:
        hour -= 6
    minute = rng.choice(["00", "15", "30", "45"])
    def clock(h):
        if lang == "fr":
            return f"{h} h" if minute == "00" else f"{h} h {minute}"
        return f"{h:02d}:{minute}"
    n = rng.randint(2, 3 if family == "volleyball" else 5)
    return dict(day=day, nextday=nextday, menuday=days[(days.index(day) + 1) % 5],
                time=clock(hour), old=clock(hour - 1), later=clock(hour + 2),
                n=n, bar=n + 3, amount=rng.choice([10, 12, 15, 20, 25, 30]),
                size=rng.choice([36, 38, 40, 42, 44, 46]))


def variants(family, lang):
    frames = PARENTS if family in SCHOOL else FRAMES
    def frame(key):
        return frames[key][lang]

    plan = random.Random(SEED + family)
    pairs = list(itertools.permutations(range(4), 2))
    plan.shuffle(pairs)
    for index in range(37):
        rng = random.Random(f"{SEED}:{family}:{index}")
        fields = values(rng, family, lang)
        actions, updates, facts, story = [], [], [], []
        for source in FIRST, SECOND:
            prose, a, b, u, v, fact = source[family][lang].format(**fields).split("|")
            story.extend(prose.split(" / "))
            actions.extend([a, b])
            updates.extend([u, v])
            facts.append(fact)

        if family == "lunch":
            require(fields["day"] != fields["menuday"], "menu and cancellation on same day")
            require(fields["menuday"] in actions[2] and fields["day"] in actions[0], family)
        questions = QUESTIONS[family][lang].format(**fields).split("|")
        require(len(questions) == 4 and len(set(questions + actions)) == 8, family)
        if family == "lunch":
            require(fields["menuday"] in questions[2] and fields["day"] in questions[0], family)
        style = random.Random(f"voice:{family}:{index}")
        ask = [style.random() < 0.45 for _ in actions]

        def action(k, status="active"):
            if ask[k]:
                return Mark(questions[k], status, " ?" if lang == "fr" else "?")
            return Mark(actions[k], status)

        def past(k):
            return action(k, "withdrawn" if updates[k].startswith("-") else "completed")

        def resolved(k):
            return updates[k].removeprefix("-")

        def emit(*paragraphs):
            return compose(family, lang, paragraphs)

        i, j = pairs[index % len(pairs)]
        detail = [story[0], story[1]]
        context = [story[2], story[3]]
        if index % 4 in (1, 2) and family not in {"conversation", "shelter", "relay", "photo", "doubles"}:
            detail, context = context, detail
        if index % 5 == 0:
            context = ["\n\n".join(context)]
        if index % 7 == 0:
            detail = ["\n\n".join(detail)]
        lead = frame(rng.choice(["list", "list2", "list3"]))
        change = frame(rng.choice(["update", "update2"]))
        one = frame(rng.choice(["one", "one2"]))
        extra = frame(rng.choice(["last", "last2"]))
        fact = Mark(facts[index % 2])
        notice = [frame(rng.choice(["change", "change2"])), fact]

        if index < 12:
            # Changing just the resolution keeps request wording and order matched.
            for dropped in i, j:
                a, b = [past(k) if k == dropped else action(k) for k in (i, j)]
                follow = resolved(dropped)
                if index == 0:
                    yield emit(detail, [lead], [a, b], context, [change, follow])
                elif index == 1:
                    yield emit([lead, a, b], [follow, frame("open")])
                elif index == 2:
                    yield emit(detail, context, [lead, a, b], [change, follow, frame("open2")])
                elif index == 3:
                    yield emit([lead], [a], [b], detail, [change, follow], context)
                elif index == 4:
                    yield emit([follow, frame("initial2")], [a], [b])
                elif index == 5:
                    yield emit(detail, [follow, frame("initial")], [a, b], context)
                elif index == 6:
                    yield emit([lead, a, b], detail, context, [follow, frame("open")])
                elif index == 7:
                    yield emit(detail, [lead, a], [b], [change, follow])
                elif index == 8:
                    yield emit(detail, [lead], [a], [b], [follow, frame("open2")], context)
                elif index == 9:
                    yield emit(detail, context, [follow, frame("initial2")], [a], [b])
                elif index == 10:
                    yield emit([a, b], [change, follow])
                else:
                    yield emit([lead], [a, b], [change, follow], detail, context)
        elif index < 16:
            both = frame(rng.choice(["both", "both2"]))
            if index == 12:
                yield emit([both, action(i)], detail, context, [action(j)])
            elif index == 13:
                yield emit([both], [action(i)], [action(j)])
            elif index == 14:
                yield emit(detail, [action(i)], context, [extra, action(j)])
            else:
                yield emit([action(i)], context, [action(j)])
        elif index < 20:
            closed = [resolved(i), resolved(j)]
            if index % 2:
                closed.reverse()
            if index == 16:
                yield emit(detail, [lead, past(i), past(j)], context, closed, [frame("all")])
            elif index == 17:
                yield emit([past(i)], [resolved(i)])
            elif index == 18:
                yield emit([frame("one"), past(i), resolved(i)], detail, context,
                           [frame("one2"), past(j), resolved(j)])
            else:
                yield emit(detail, context, [lead], [past(i)], [past(j)], [change, *closed])
        elif index < 24:
            start, end, status = [
                ("ambiguous", "unsure2", "ambiguous"),
                ("ambiguous2", "unsure", "ambiguous"),
                ("other", "theirs", "irrelevant"),
                ("other2", "examples", "irrelevant"),
            ][index - 20]
            requests = [action(i, status), action(j, status)]
            if index % 2:
                yield emit([frame(start)], requests, [frame(end)])
            else:
                yield emit(detail, [frame(start)], requests, [frame(end)], context)
        elif index < 28:
            if index == 24:
                yield emit(notice, detail, context, [extra, action(i)])
            elif index == 25:
                yield emit([action(i)], [fact])
            elif index == 26:
                yield emit(detail, [action(i)], context, notice)
            else:
                yield emit([fact], detail, [action(i)])
        elif index < 32:
            if index == 28:
                yield emit([one, past(i)], detail, [resolved(i)], context, notice)
            elif index == 29:
                yield emit(notice, [one, past(i), resolved(i)])
            elif index == 30:
                yield emit(detail, [one], [past(i)], [change, resolved(i)], notice, context)
            else:
                yield emit([fact], context, detail, [one, past(i), resolved(i)])
        elif index == 32:
            # The same two notices exchange validity without moving in the message.
            notice_key, verdict = rng.choice([("notices", "lost"), ("notices2", "kept")])
            rng.shuffle(facts)
            long_form = rng.choice([True, False])
            for dropped in range(2):
                lines = [Mark(s, "withdrawn" if k == dropped else "active")
                         for k, s in enumerate(facts)]
                yield emit(detail if long_form else [], [frame(notice_key)], [lines[0]],
                           [lines[1]], [frame(verdict + str(dropped))], context if long_form else [])
        elif index == 33:
            yield emit(detail, context, [extra, action(i)])
        elif index == 34:
            yield emit([action(i)], detail)
        elif index == 35:
            yield emit([extra, action(i)], detail, context)
        else:
            yield emit([action(i)])


def validate(rows):
    require(len(rows) == len({r["id"] for r in rows}) == 5000, "ids")
    require(len({r["text"] for r in rows}) == 5000, "duplicate body")
    require(Counter((r["family_id"], r["language"]) for r in rows) ==
            Counter({("community-" + f, l): 50 for f in FIRST for l in DAYS}), "balance")
    for r in rows:
        text = r["text"]
        require(text == normalize("NFC", text.strip()), r["id"])
        require(r["id"].startswith("community-") and r["split"] == "train", r["id"])
        require(not re.search(r"[{}<>|]| {2,}| / |\n{3}", text), r["id"])
        for key in ["candidates", "spans"]:
            last = 0
            for item in r[key]:
                a, b = item["start"], item["end"]
                require(last <= a < b <= len(text), r["id"])
                require(text[a:b] == item["text"] == item["text"].strip(), r["id"])
                require(a == 0 or text[a-1].isspace(), r["id"])
                require(text[b] in ".?" or text[b:b+2] == " ?", r["id"])
                # Independent byte slices catch accidental confusion between code points
                # and encoded offsets when a sentence contains accented letters.
                start = len(text[:a].encode("utf-16-le"))
                end = len(text[:b].encode("utf-16-le"))
                require(text.encode("utf-16-le")[start:end].decode("utf-16-le") == item["text"], r["id"])
                last = b
        require(all(c["status"] in STATES and text.count(c["text"]) == 1
                    for c in r["candidates"]), r["id"])
        require([without_status(c) for c in r["candidates"] if c["status"] == "active"] ==
                r["spans"], r["id"])


def build():
    rows = []
    for family in FIRST:
        for lang in DAYS:
            group = list(variants(family, lang))
            for position in [*range(0, 24, 2), 44]:
                x, y = group[position:position+2]
                a, b = x["candidates"], y["candidates"]
                require([c["text"] for c in a] == [c["text"] for c in b], family)
                lengths = [len(WORD.findall(r["text"])) for r in (x, y)]
                require(abs(lengths[0] - lengths[1]) <= 10, f"pair length mismatch in {family}")
                require(x["text"] != y["text"], family)
                require(x["spans"] == [without_status(a[1])] and
                        y["spans"] == [without_status(b[0])], family)
            rows.extend(group)
    random.Random(SEED).shuffle(rows)
    validate(rows)
    return rows


def serialize(rows):
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for r in rows).encode("utf8")


def report(rows, digest):
    table = []
    long_total = 0
    for lang in DAYS:
        subset = [r for r in rows if r["language"] == lang]
        lengths = [len(WORD.findall(r["text"])) for r in subset]
        over = sum(n > 150 for n in lengths)
        require(over >= len(subset) / 2, f"too few long messages in {lang}")
        long_total += over
        phrases = {c["text"] for r in subset for c in r["candidates"]}
        table.append(f"| {lang} | {len(subset)} | {sum(n < 75 for n in lengths)} | "
                     f"{sum(75 <= n <= 150 for n in lengths)} | {over} | "
                     f"{median(lengths):g} | {min(lengths)} to {max(lengths)} | {len(phrases)} |")

    labels = Counter(c["status"] for r in rows for c in r["candidates"])
    cardinality = Counter(len(r["spans"]) for r in rows)
    late = sum(bool(r["spans"]) and r["spans"][0]["start"] >= .75 * len(r["text"])
               for r in rows)
    questions = Counter(c["status"] for r in rows for c in r["candidates"]
                        if r["text"][c["end"]:].lstrip().startswith("?"))
    return f"""# Community highlighting training shard

The generator produced {len(rows):,} distinct message bodies from 25 independently written scenarios.
All rows are synthetic training data. No real correspondence or identities were used.

## What varies

Seven families cover volunteering, six cover sports, six cover school and six cover lessons.
Each family has two related accounts of events, four requests with an imperative and a question
form, four follow-ups and two potentially important facts. That makes 100 underlying requests,
200 request phrasings and 50 facts per language before substituting values. The four languages
share situations. Translations, changed outcomes, rewordings and slot substitutions stay in one
family. Each family contributes 50 variants per language.

Each family and language has 12 pairs of messages that keep both requests in order and change
which one the follow-up resolves. That gives 1,200 action pairs across the shard. Another 100
pairs change which of two notices still applies. Each pair differs by at most ten words in length.
Other messages have two live requests, a single request, a fact with a past or current request,
or no live information. In {late:,} messages the first highlight starts in the last quarter of the body
by code point.

## Generated counts

| Language | Rows | Under 75 | 75 to 150 | Over 150 | Median words | Range | Distinct candidate texts |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
{chr(10).join(table)}

{long_total:,} messages ({long_total / len(rows):.1%}) exceed 150 words. The count uses runs of letters or
digits with internal hyphens or apostrophes. Raw and meaningful lengths use the same plain body.
There are no signature blocks, quoted threads, hidden regions or supplied masks.

The {sum(labels.values()):,} candidates comprise {labels["active"]:,} active, {labels["completed"]:,} completed,
{labels["withdrawn"]:,} withdrawn, {labels["ambiguous"]:,} ambiguous and {labels["irrelevant"]:,} irrelevant
phrases. Of the {sum(questions.values()):,} requests phrased as questions, {questions["active"]:,} are active.
There are {cardinality[0]:,} messages without highlights, {cardinality[1]:,} with one and {cardinality[2]:,} with two.
Spans retain their conditions, amounts and dates. They omit final sentence punctuation.
The density and minimum length settings do not remove gold phrases.

## Limits

Counts describe generated variants. Repeated passages, shared update wording and changes to
numbers inflate the apparent diversity. Some updates state the disposition of a request more
explicitly than ordinary correspondence would. Most actions occupy a sentence and the same
layouts recur in translation. The data uses Swiss conventions and contains no real mail threads.
The author sampled the output in all four languages. No independent language review or human
agreement study took place. These checks do not measure model quality.

## Reproduction

Run `python3 -B generate.py` here for a read-only replay. It checks the JSONL bytes, the digest,
body uniqueness, family and language counts, matched pairs, character boundaries, ordering,
non-overlap, exact substrings and the correspondence between active candidates and gold spans.
To build a new copy in an empty output location, copy the generator and its five source text
files there and run `python3 -B generate.py --seal`. It refuses to overwrite any output.
The generator never calls a predictor or sends data to a service.

SHA256 of `data.jsonl`

`{digest}`
"""


def atomic_write(name, payload):
    target = ROOT / name
    require(not target.exists(), f"Refusing to overwrite {target}")
    with NamedTemporaryFile(dir=ROOT, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            # A same-directory hard link publishes the complete file without replacing a peer.
            os.link(temp, target)
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true", help="Write a fresh shard once")
    args = parser.parse_args()
    data = ROOT / "data.jsonl"
    ready = ROOT / "READY"
    notes = ROOT / "REPORT.md"
    if args.seal:
        require(not any(p.exists() for p in (data, ready, notes)), "Output already exists")

    rows = build()
    encoded = serialize(rows)
    digest = hashlib.sha256(encoded).hexdigest()
    summary = report(rows, digest)
    marker = (digest + "\n").encode("ascii")
    if args.seal:
        require(serialize(build()) == encoded, "Replay differs")
        atomic_write(data.name, encoded)
        atomic_write(notes.name, summary.encode("utf8"))

    if data.exists() or ready.exists() or notes.exists():
        raw = data.read_bytes()
        require(raw == encoded, "On-disk data differs from replay")
        validate([json.loads(line) for line in raw.splitlines()])
        require(notes.read_bytes() == summary.encode("utf8"), "Report differs")
        if args.seal:
            atomic_write(ready.name, marker)
        require(ready.read_bytes() == marker, "Invalid READY digest")
        print(f"Verified {len(rows)} rows, SHA256 {digest}")
    else:
        print(summary)


if __name__ == "__main__":
    main()
