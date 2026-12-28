"""Build the corrections shard from the four aligned language rows in each block."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
LANGUAGES = ("en", "de", "fr", "it")
STATUSES = dict(a="active", w="withdrawn", c="completed", i="irrelevant", u="ambiguous")
SLOT = re.compile(r"\{([hdpqABFGKUV])\}")
CHOICE = re.compile(r"\[([^\[\]/]+)/([^\[\]/]+)\]")


def blocks(name):
    result = {}
    for block in (ROOT / f"{name}.txt").read_text(encoding="utf8").strip().split("\n\n"):
        header, *lines = block.splitlines()
        if not header.startswith("# ") or header[2:] in result:
            raise ValueError(header)
        result[header[2:]] = dict(zip(LANGUAGES, lines, strict=True))
    return result


def choice(line, side):
    return CHOICE.sub(lambda match: match[side + 1], line)


def slots(case, details, alternate, revision, family, name):
    # Keep the same choices across languages and across both sides of a pair.
    a_index, b_index, reverse, fact_index, fact_side, kept_side, intro, edit_side = (
        byte % 2 for byte in sha256(f"{family}-{name}".encode()).digest()[:8]
    )
    # Complement two draws so every phrase occurs on both sides of a correction.
    baseline = sha256(family.encode()).digest()
    if name in ("minutes", "done"):
        a_index = (baseline[0] % 2) ^ (name == "done")
        b_index = (baseline[1] % 2) ^ (name == "done")
    if name in ("correction", "versions"):
        fact_index = (baseline[3] % 2) ^ (name == "versions")

    h, d, a, b, f = case.split("|")
    other_h, other_d, change = revision.split("|")
    if intro:
        h, d = other_h, other_d
    p, q = details.split("|")
    alt_a, alt_b, alt_f = alternate.split("|")
    a, b = (a, alt_a)[a_index], (b, alt_b)[b_index]
    if reverse:
        a, b = b, a
    if fact_index:
        f, alt_f = alt_f, f
    return dict(
        h=h, d=d, p=p, q=q, A=a, B=b,
        F=choice(f, fact_side), G=choice(f, 1 - fact_side),
        K=choice(alt_f, kept_side),
        U=choice(change, edit_side), V=choice(change, 1 - edit_side),
    )


def render(template, values, labels):
    # Place annotations as we append phrases. Repeated words never require a search.
    text = ""
    candidates = []
    for i, part in enumerate(SLOT.split(template.replace("~", "\n\n").replace("^", "\n"))):
        if i % 2 == 0:
            text += part
            continue
        phrase = values[part]
        if part.isupper():
            candidates.append(dict(start=len(text), end=len(text) + len(phrase), text=phrase))
        text += phrase
    spans = []
    for candidate, label in zip(candidates, labels, strict=True):
        if label == "a":
            spans.append(candidate.copy())
        candidate["status"] = STATUSES[label]
    return dict(text=text, candidates=candidates, spans=spans)


def pairs():
    cases, details, extra, revisions, messages = map(
        blocks, ("scenarios", "details", "alternatives", "revisions", "messages")
    )
    assert cases.keys() == details.keys() == extra.keys() == revisions.keys()
    for family, case in cases.items():
        for header, translations in messages.items():
            name, left, right = header.split()
            key = f"{family}-{name}"
            for lang in LANGUAGES:
                values = slots(case[lang], details[family][lang], extra[family][lang],
                               revisions[family][lang], family, name)
                pair = []
                for side, labels in enumerate((left, right)):
                    uid = sha256(f"{key}-{lang}-{side}".encode()).hexdigest()[:20]
                    pair.append(dict(id="corrections-" + uid, family_id="corrections-" + family,
                                     language=lang, split="train",
                                     **render(choice(translations[lang], side), values, labels)))
                yield name, pair


def build():
    if (ROOT / "READY").exists():
        raise RuntimeError("Shard is sealed")
    rows = sorted((row for _, pair in pairs() for row in pair), key=lambda row: row["id"])
    if len(rows) != 5000 or len({row["text"] for row in rows}) != len(rows):
        raise ValueError("Unexpected size or repeated messages")
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=ROOT, delete=False) as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, ROOT / "data.jsonl")


if __name__ == "__main__":
    build()
