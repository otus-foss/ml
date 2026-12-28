"""Generate the private deadlines training shard. Run from this directory with Python 3.10+."""

import hashlib
import json
import os
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
LANGS = ("en", "de", "fr", "it")
WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
MONTHS = (
    ("March", "März", "mars", "marzo"),
    ("May", "Mai", "mai", "maggio"),
    ("June", "Juni", "juin", "giugno"),
    ("September", "September", "septembre", "settembre"),
    ("October", "Oktober", "octobre", "ottobre"),
    ("November", "November", "novembre", "novembre"),
)
DEADLINES = (
    ("by {d}", "bis zum {d}", "avant le {d}", "entro il {d}"),
    ("by {d} at {h}:00", "bis {d} um {h} Uhr", "avant le {d} à {h} h", "entro le {h} del {d}"),
    ("by noon on {d}", "bis {d} um 12 Uhr", "avant midi le {d}", "entro mezzogiorno del {d}"),
    ("before Friday", "vor Freitag", "avant vendredi", "prima di venerdì"),
    ("by tomorrow morning", "bis morgen früh", "avant demain matin", "entro domattina"),
    ("by the end of the week", "bis Ende der Woche", "avant la fin de la semaine", "entro fine settimana"),
    ("by Thursday at {h}:00", "bis Donnerstag um {h} Uhr", "avant jeudi à {h} h", "entro le {h} di giovedì"),
    ("before the next meeting", "vor der nächsten Sitzung", "avant la prochaine réunion", "prima della prossima riunione"),
    ("by close of business today", "bis heute Abend", "avant ce soir", "entro stasera"),
    ("by noon tomorrow", "bis morgen Mittag", "avant midi demain", "entro mezzogiorno di domani"),
)
STATUS = {"c": "completed", "i": "irrelevant", "a": "ambiguous", "w": "withdrawn"}
ACTIVE = "active"


def blocks(filename):
    for block in (ROOT / filename).read_text(encoding="utf-8").strip().split("\n\n"):
        title, *translations = block.splitlines()
        assert len(translations) == 4 and title.startswith("[") and title.endswith("]")
        yield title[1:-1], translations


def sources():
    contexts = defaultdict(list)
    for domain, passages in blocks("context.txt"):
        contexts[domain].append(passages)
    phrases = defaultdict(list)
    for line in (ROOT / "phrases.txt").read_text(encoding="utf-8").splitlines():
        key, *translations = line.split("|")
        assert len(translations) == 4
        phrases[key].append(translations)
    projects = list(blocks("projects.txt"))
    assert len(projects) == len(dict(projects)) == 50
    return contexts, phrases, projects


@dataclass(frozen=True)
class Mark:
    sentence: str
    status: str = ACTIVE


def render(parts):
    text = ""
    candidates = []
    for part in parts:
        if isinstance(part, Mark):
            start = len(text)
            phrase = part.sentence.removesuffix("?").rstrip()
            text += phrase
            candidates.append(dict(start=start, end=len(text), text=phrase, status=part.status))
            text += part.sentence[len(phrase):] or "."
        else:
            text += part
    spans = [dict(start=c["start"], end=c["end"], text=c["text"])
             for c in candidates if c["status"] == ACTIVE]
    return dict(text=text, spans=spans, candidates=candidates)


def join(sep, blocks):
    parts = []
    for block in blocks:
        if block:
            if parts:
                parts.append(sep)
            parts.extend(block)
    return parts


def calendar(lang, month, day):
    return f"{day}{'.' if lang == 1 else ''} {month[lang]}"


def case(project, translation, contexts, phrases, lang, number, slot):
    # Paired variants share the same wording and layout up to the resolution.
    seed = slot // 2 if slot < 12 else slot
    rng = random.Random(f"deadlines/{project}/{seed}")
    lead, *lines = translation.split("|")
    assert len(lines) == 5
    month = rng.choice(MONTHS)
    first_day = rng.randint(12, 18)
    quantities = {
        "film/festival": (3, 4, 5, 6),
        "venue/relay": (2, 3, 4, 5),
        "field/birds": (3, 4, 5, 6),
        "course/weaving": (4, 5, 6, 7),
        "course/radio": (6, 10, 12, 14),
        "move/library": (3, 4, 5, 6),
        "move/reception": (3, 4, 5, 6),
        "supply/bakery": (5, 10, 15, 20, 25),
        "supply/chairs": (12, 24, 48),
        "venue/piano": (3, 4, 5, 7),
        "film/subtitles": (28, 30, 32, 34, 36),
    }
    counts = quantities.get(project, (12, 14, 15, 16, 18, 20, 24, 25, 30, 32, 36, 40, 48))
    quantity = rng.choice(counts)
    deadline = rng.randrange(len(DEADLINES))
    hour = rng.choice((10, 14, 15, 16, 17, 18))
    long_form = slot < 8 or slot >= 16
    style = rng.randrange(7)
    layout = rng.randrange(6)
    if slot < 12:
        schedule = list(combinations(range(4), 2))
        random.Random(project).shuffle(schedule)
        indices = list(schedule[seed])
        rng.shuffle(indices)
    else:
        indices = rng.sample(range(4), 2)
    a, b = indices

    def say(name):
        return rng.choice(phrases[name])[lang]

    def mark(index, status=ACTIVE, *, revised=False):
        day = first_day + (7 if index == 4 else 0) + (2 if revised else 0)
        date = calendar(lang, month, day)
        form = deadline if index < 4 else 0
        if index == b and slot < 12 and style % 2:
            form = (deadline + 3) % len(DEADLINES)
        if revised and form > 2:
            form = 1
        when = DEADLINES[form][lang].format(d=date, h=hour)
        count = counts[(counts.index(quantity) + 1) % len(counts)] if revised else quantity
        phrase = lines[index].replace("@", when).replace("%", date).replace("#", str(count))
        return Mark(phrase, status)

    def pair(left, right):
        if style == 0:
            return ["1. ", left, "\n2. ", right]
        if style == 1:
            return ["• ", left, "\n• ", right]
        if style == 2:
            return ["A. ", left, "\nB. ", right]
        return [left, "\n\n" if style == 3 else "\n", right]

    paras = rng.sample(contexts[project.split("/")[0]], 3)
    background = [[lead], [paras[0][lang]], [paras[1][lang]]] if long_form else []
    if long_form:
        # A third project note or a description of the handover explains the provenance.
        background.append([paras[2][lang] if rng.randrange(3) == 0 else say("note")])
    elif slot in (9, 8, 13, 23) and layout % 2:
        background = [[lead], [paras[0][lang]]]
    elif rng.randrange(3) == 0:
        background = [[lead]]
    sep = rng.choice(("\n", "\n\n", " "))
    start = []
    end = []
    middle = []
    if slot < 12:
        statuses = ["completed", "withdrawn", "irrelevant", "ambiguous", "completed", "withdrawn"]
        kind = statuses[(seed + number) % 6]
        inactive = slot % 2
        code = next(k for k, v in STATUS.items() if v == kind)
        resolution = say(code + str(inactive))
        requests = pair(mark(a, kind if inactive == 0 else ACTIVE),
                        mark(b, kind if inactive == 1 else ACTIVE))
        introduction = [say("list")]
        if layout == 0:
            start = [resolution, "\n\n", *requests]
        elif layout == 1:
            start = introduction + ["\n", *requests]
            end = [resolution]
        elif layout == 2:
            middle = [resolution, "\n", *requests]
        elif layout == 3:
            end = introduction + ["\n", *requests, "\n\n", resolution]
        elif layout == 4:
            start = [*requests, "\n\n", resolution]
        else:
            middle = introduction + ["\n", *requests, "\n", resolution]
    elif slot == 12:
        end = [mark(a)]
    elif slot in (13, 15, 18):
        kind = ("completed", "withdrawn", "irrelevant", "ambiguous")[(number + slot) % 4]
        start = [say("old"), sep, mark(a, kind)]
        end = [say(kind)]
    elif slot == 14:
        end = [mark(4)]
    elif slot == 16:
        end = [say("extra"), sep, mark(a)]
    elif slot == 17:
        start = [mark(4)]
        end = [mark(a)]
        if number % 2:
            start, end = end, start
    elif slot in (19, 23):
        reverse = (number + slot // 4) % 2
        left, right = ("withdrawn", "completed") if reverse else ("completed", "withdrawn")
        start = [say("list"), "\n", *pair(mark(a, left), mark(b, right))]
        end = [say("reverse" if reverse else "closed")]
    elif slot == 20:
        if project == "move/studio":
            a, b = 0, 3
        middle = [say("both"), "\n", *pair(mark(a), mark(b))]
    elif slot == 21:
        start = [say("prior"), sep, mark(4, "withdrawn")]
        end = [say("obsolete")]
    elif slot == 22:
        # The old and new versions must differ even if only a quantity changes.
        dated = [i for i, line in enumerate(lines) if any(c in line for c in "@%#")]
        target = rng.choice(dated)
        old = [mark(target, "withdrawn")]
        new = [say("new"), sep, mark(target, revised=True)]
        if number % 2:
            start, end = new, [say("outdated"), sep, *old]
        else:
            start, end = [say("prior"), sep, *old], new
    elif slot == 24:
        if number % 2:
            middle = [say("old"), sep, mark(a)]
            end = [say("active")]
        else:
            middle = [mark(a)]
    else:
        raise ValueError(slot)
    if long_form:
        offset = rng.choice((1, 2, 3))
        blocks = [start, *background[:offset], middle, *background[offset:], end]
    else:
        blocks = [*background, start, middle, end]
    return render(join("\n\n", blocks))


def rows():
    contexts, phrases, projects = sources()
    generated = []
    for number, (project, translations) in enumerate(projects):
        family = "deadlines-" + project.split("/")[1]
        for lang, translation in enumerate(translations):
            for slot in range(25):
                key = f"{family}-{LANGS[lang]}-{slot:02d}"
                body = case(project, translation, contexts, phrases, lang, number, slot)
                generated.append(dict(id=key, family_id=family, language=LANGS[lang], split="train", **body))
    random.Random("deadlines order v1").shuffle(generated)
    return generated


def encoded(records):
    for record in records:
        yield (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def generate():
    if (ROOT / "READY").exists():
        raise SystemExit("The shard is sealed.")
    records = rows()
    assert len({r["text"] for r in records}) == len(records) == 5000
    with NamedTemporaryFile(dir=ROOT, delete=False) as output:
        output.writelines(encoded(records))
        output.flush()
        os.fsync(output.fileno())
    os.replace(output.name, ROOT / "data.jsonl")
    print(hashlib.sha256((ROOT / "data.jsonl").read_bytes()).hexdigest())


if __name__ == "__main__":
    generate()
