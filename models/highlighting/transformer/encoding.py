from dataclasses import dataclass

import sentencepiece as spm

from vendor.cleaning import detect_excluded_regions
from vendor.units import count_units
from vendor.utf16 import Utf16Map, subtract_intervals


@dataclass
class Body:
    text: str
    offsets: Utf16Map
    blocks: list
    units: int
    protected: list


def prepare(record):
    text = record["text"]
    offsets = Utf16Map(text)

    def ranges(key):
        pairs = record.get(key, [])
        for a, b in pairs:
            if type(a) is not int or type(b) is not int or not 0 <= a < b <= offsets.u16_len:
                raise ValueError("Invalid UTF-16 interval")
            for i in (a, b):
                if offsets.u16_to_cp_start(i) != offsets.u16_to_cp_end(i):
                    raise ValueError("Split surrogate")
        return offsets.u16_ranges_to_cp(pairs)

    masks = ranges("excluded") if "excluded" in record else detect_excluded_regions(text)
    blocks = subtract_intervals(len(text), masks)
    units = sum(count_units(text[a:b]) for a, b in blocks)
    return Body(text, offsets, blocks, units, ranges("links") + ranges("emphasis"))


@dataclass
class Window:
    ids: list
    spans: list
    targets: list


def tokenize(tokenizer, body, gold=()):
    result = []
    for a, b in body.blocks:
        raw = body.text[a:b]
        if not raw.strip():
            continue
        # SentencePiece 0.2.3 reports UTF-8 bytes. Map each byte boundary back to displayed text.
        boundaries = {0: a}
        position = 0
        for index, c in enumerate(raw, a + 1):
            position += len(c.encode("utf-8"))
            boundaries[position] = index
        for t in tokenizer.encode(raw, return_type="proto").pieces:
            at, end = boundaries[t.begin], boundaries[t.end]
            assert body.text[at:end] == t.surface
            start = end - len(t.surface.lstrip())
            target = int(any(start < y and x < end for x, y in gold)) if end > start else -100
            result.append((t.id + 2 if t.id >= 3 else 2, (start, end), target))
    return result


def windows(tokens, width=192, overlap=40):
    for start in range(0, len(tokens), width - overlap):
        section = tokens[start : start + width]
        ids, spans, labels = map(list, zip(*section))
        yield Window([0] + ids + [1], spans, [-100] + labels + [-100])
        if start + width >= len(tokens):
            break


def tokenizer_at(file):
    return spm.SentencePieceProcessor(model_file=str(file))
