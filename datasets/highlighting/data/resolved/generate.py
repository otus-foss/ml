"""Build and check the private resolved shard using the Python standard library."""

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
LANGS = ("en", "de", "fr", "it")
STATUS = dict(a="active", c="completed", w="withdrawn", u="ambiguous", i="irrelevant")
WORDS = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
SLOT = re.compile(r"\[([ABC])\]")
ORDINALS = {
    "en": ("first", "second"),
    "de": ("erste", "zweite"),
    "fr": ("premier", "deuxième"),
    "it": ("primo", "secondo"),
}


def blocks(stem):
    source = (ROOT / f"{stem}.txt").read_text(encoding="utf-8").strip()
    for block in source.split("\n\n"):
        title, *lines = block.splitlines()
        assert title.startswith("# ") and len(lines) == len(LANGS)
        assert all(line.strip() == line and line for line in lines)
        yield title[2:], dict(zip(LANGS, lines))


def values(lang, index):
    day = (12, 13, 14, 15, 16, 17, 19, 20, 22, 23, 24, 25, 26)[index % 13]
    month = dict(en=f"{day} May", de=f"{day}. Mai", fr=f"{day} mai", it=f"{day} maggio")
    sep = " h " if lang == "fr" else ":"
    minute = (0, 15, 30, 45)[index % 4]
    return dict(
        day=month[lang],
        time=f"{13 + (index % 5)}{sep}{minute:02d}",
        late=f"{19 + (index % 4)}{sep}30",
        n=3 + index % 7,
        mins=30 + index % 5 * 10,
        cash=(35, 40, 65, 90, 50, 75, 80, 95)[index % 8],
    )


def ordinal_line(wording, lang, key, side, style):
    terms = ORDINALS[lang]
    if key in ("cancel", "unsure", "only"):
        if lang == "fr":
            terms = ("première", "deuxième")
        if lang == "it":
            terms = ("prima", "seconda")
    elif lang == "de" and key == "done":
        terms = ("ersten", "zweiten")
    x, y = terms[side], terms[1 - side]
    suffix = style % 3 or ""
    return wording[f"{key}{suffix}"][lang].format(x=x, y=y, xd=x + "n", yd=y + "n")


def compose(variant, lang, fields, history, context, codes, wording, number):
    """Return display copy with action placeholders and their statuses in A/B/C order."""
    scene, _, _, a_note, b_note, _ = fields
    action_list = "[A].\n[B]."
    reversed_list = "[B].\n[A]."
    numbered = "1. [A].\n2. [B]."
    bullets = "• [B]\n• [A]"
    notes = f"{a_note} {b_note}"
    story = f"{scene} {history}"

    def line(key):
        return wording[key][lang]

    def mail(*parts):
        return "\n\n".join(parts)

    if variant < 16:
        layout, side = divmod(variant, 2)
        note = (a_note, b_note)[side]
        state = [codes[side], codes[side], "c", "w", "c", "u", "w", "c"][layout]
        obsolete = side if layout != 6 else 1 - side
        labels = state + "a" if obsolete == 0 else "a" + state

        def update(key):
            return ordinal_line(wording, lang, key, side, number + layout)

        if layout == 0:
            return mail(scene, "[A]. [B].", note), labels
        if layout == 1:
            return mail(context, story, line("list"), bullets, line("later"), note), labels
        if layout == 2:
            return mail(update("done"), numbered, story, context), labels
        if layout == 3:
            return mail(story, line("shortlist"), action_list, context, update("cancel")), labels
        if layout == 4:
            return mail(numbered, update("finished")), labels
        if layout == 5:
            return mail(scene, history, context, line("paper"), action_list, update("unsure")), labels
        if layout == 6:
            return mail(update("only"), reversed_list, scene), labels
        return mail(line("list"), numbered, context, story, update("undone")), labels

    if variant == 16:
        return mail(line("shortlist"), action_list, notes), codes
    if variant == 17:
        return mail(context, story, line("paper"), reversed_list, b_note, a_note), codes
    if variant in (18, 22):
        lead = line("apart" if variant == 18 else "outside")
        return mail(story, action_list, notes, context, lead, "[C]."), codes + ("a" if variant == 18 else "i")
    if variant == 19:
        if number % 3 == 0:
            return mail("[C].", "[B]. [A].", b_note, a_note), codes + "a"
        if number % 3 == 1:
            return mail("[B].", b_note, "[C].", "[A].", a_note), codes + "a"
        return mail("[B]. [A].", b_note, a_note, "[C]."), codes + "a"
    if variant in (20, 21):
        if number % 2:
            items = "[A].\n[C].\n[B]."
            key = "middle" if variant == 20 else "top"
        else:
            items = "[C].\n[A].\n[B]."
            key = "start" if variant == 20 else "center"
        labels = "c" + codes[1] + "a" if variant == 20 else "a" + codes[1] + "i"
        return mail(scene, history, line("paper"), items, context, b_note, line(key)), labels
    if variant == 23:
        return mail(story, context, line("paper"), bullets, line("restored")), "aa"
    if variant == 24:
        if number % 2:
            return mail(story, line("paper"), "[B].", b_note, context, line("before"), "[C]."), "-" + codes[1] + "a"
        return mail(line("before"), "[C].", story, context, line("paper"), "[A].", a_note), codes[0] + "-a"
    raise ValueError(variant)


def render(body, labels, fields):
    pieces, candidates, spans = [], [], []
    pos = 0
    for match in SLOT.finditer(body):
        pieces.append(body[pos:match.start()])
        idx = "ABC".index(match[1])
        phrase = fields[(1, 2, 5)[idx]]
        start = sum(map(len, pieces))
        span = dict(start=start, end=start + len(phrase), text=phrase)
        pieces.append(phrase)
        candidates.append(dict(span, status=STATUS[labels[idx]]))
        if labels[idx] == "a":
            spans.append(span)
        pos = match.end()
    pieces.append(body[pos:])
    assert len(candidates) == len(labels.replace("-", ""))
    return "".join(pieces), spans, candidates


def rows():
    contexts = dict(blocks("context"))
    histories = dict(blocks("histories"))
    wording = dict(blocks("wording"))
    for number, (header, translations) in enumerate(blocks("scenes")):
        name, codes = header.split()
        if number % 5 == 0:
            context = contexts[name]
        for lang in LANGS:
            for variant in range(25):
                slot = variant // 2 if variant < 16 else {21: 12, 22: 10}.get(variant, variant - 8)
                fields = translations[lang].format(**values(lang, 11 * number + slot)).split("|")
                assert len(fields) == 6
                body, labels = compose(variant, lang, fields, histories[name][lang],
                                       context[lang], codes, wording, number)
                text, spans, candidates = render(body, labels, fields)
                yield dict(id=f"resolved-{name}-{lang}-{variant:02d}", family_id=f"resolved-{name}",
                           language=lang, split="train", text=text, spans=spans, candidates=candidates)


def validate(records):
    assert len(records) == len({r["id"] for r in records}) == len({r["text"] for r in records}) == 5000
    assert Counter(r["language"] for r in records) == {lang: 1250 for lang in LANGS}
    families = Counter(r["family_id"] for r in records)
    assert len(families) == 50 and set(families.values()) == {100}
    for row in records:
        text = row["text"]
        assert row["id"].startswith(row["family_id"] + "-") and row["family_id"].startswith("resolved-")
        assert row["split"] == "train" and not re.search(r"[<>\[\]{}]|  |\n\n\n", text)
        for key in ("spans", "candidates"):
            previous = 0
            for item in row[key]:
                start, end = item["start"], item["end"]
                assert previous <= start < end <= len(text) and text[start:end] == item["text"]
                assert item["text"].strip() == item["text"]
                previous = end
        assert all(c["status"] in STATUS.values() for c in row["candidates"])
        assert row["spans"] == [dict(start=c["start"], end=c["end"], text=c["text"])
                                for c in row["candidates"] if c["status"] == "active"]
    for start in range(0, len(records), 25):
        group = records[start:start + 25]
        for i in (*range(0, 16, 2), 20):
            left, right = group[i:i + 2]
            assert left["text"] != right["text"]
            for a, b in zip(left["candidates"], right["candidates"], strict=True):
                assert (a["text"], a["start"], a["end"]) == (b["text"], b["start"], b["end"])
            assert len(left["spans"]) == len(right["spans"]) == 1
            assert left["spans"][0]["text"] != right["spans"][0]["text"]
        assert [c["text"] for c in group[18]["candidates"]] == [c["text"] for c in group[22]["candidates"]]
        assert len(group[18]["spans"]) == 1 and not group[22]["spans"]
    for lang in LANGS:
        subset = [r for r in records if r["language"] == lang]
        lengths = [len(WORDS.findall(r["text"])) for r in subset]
        long = sum(n > 150 for n in lengths)
        counts = Counter(c["status"] for r in subset for c in r["candidates"])
        print(lang, "above 150", long, "range", min(lengths), max(lengths), counts,
              "gold per email", Counter(len(r["spans"]) for r in subset))
        assert long >= 625
        over_budget = [
            row for row, n in zip(subset, lengths) if n >= 150
            and sum(len(WORDS.findall(s["text"])) for s in row["spans"]) > n * 8 // 100
        ]
        print("Long emails above the 8% span budget:", len(over_budget))
    print("Unique candidate strings:", len({c["text"] for r in records for c in r["candidates"]}))
    print("Active positions by (candidate count, position):",
          Counter((len(r["candidates"]), i) for r in records
                  for i, c in enumerate(r["candidates"], 1) if c["status"] == "active"))


def main():
    records = list(rows())
    validate(records)
    payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                      for r in records).encode("utf-8")
    target = ROOT / "data.jsonl"
    digest = hashlib.sha256(payload).hexdigest()
    ready = ROOT / "READY"
    if ready.exists():
        if ready.read_text().strip() != digest or target.read_bytes() != payload:
            raise SystemExit("Frozen data, digest and generated bytes do not agree")
        print("Verified frozen output without writing.")
    elif target.exists() and target.read_bytes() == payload:
        print("Verified byte-identical output.")
    else:
        with NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, target)
    print(digest)


if __name__ == "__main__":
    main()
