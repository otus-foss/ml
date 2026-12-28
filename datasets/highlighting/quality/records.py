"""Read pinned synthetic inputs without changing the original JSON lines."""
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import regex

HERE = Path(__file__).resolve().parent
ML = HERE.parents[2]
TOOLS = HERE.parent / "tools"
sys.path[1:1] = [str(TOOLS), str(ML / "models/highlighting/transformer")]
from duplicates import normalized
from validation import check_row, check_spans, scalar_text
from vendor.units import _CONTINUOUS_RUN_RE, _LINK_OR_EMAIL_RE, _WORD_TOKEN_RE, count_units
from vendor.utf16 import subtract_intervals

SOURCES = "ambiguity community corrections deadlines household meetings orders resolved social travel".split()
LANGS = ("de", "en", "fr", "it")
STATES = ("active", "ambiguous", "completed", "irrelevant", "withdrawn")
GRAPHEME = regex.compile(r"\X")
TOKEN = re.compile(r"[^\W_]+|#", re.UNICODE)
DIGITS = re.compile(r"\d+")
phrase_units = lru_cache(maxsize=150000)(count_units)


def body_units(text):
    # Skip per-character script statistics when only the vendor word regex applies.
    if _LINK_OR_EMAIL_RE.search(text) or _CONTINUOUS_RUN_RE.search(text):
        return count_units(text)
    return len(_WORD_TOKEN_RE.findall(text))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def strict_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("repeated JSON key")
    return result


def reject_constant(value):
    raise ValueError("nonfinite JSON number")


def tokens(text):
    return tuple(TOKEN.findall(DIGITS.sub("#", normalized(text))))


def candidate_context(text, candidates):
    parts = []
    previous = 0
    for c in candidates:
        parts.append(text[previous:c["start"]])
        previous = c["end"]
    parts.append(text[previous:])
    return tokens(" ".join(parts))


def bounds(span):
    return span["start"], span["end"]


def validate(row, key):
    if not isinstance(row, dict):
        raise ValueError("expected object")
    if "html" in row or row.get("split") != "train" or row.get("language") not in LANGS:
        raise ValueError("invalid format, split or language")
    for field in ("id", "family_id"):
        value = row.get(field)
        if not scalar_text(value) or not value.startswith(key + "-") or not value[len(key)+1:].strip() or re.search(r"\s", value):
            raise ValueError("invalid " + field)
    errors = check_row(row)
    if errors:
        raise ValueError(errors[0])
    text = row["text"]
    if re.search(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]|<!DOCTYPE", text, re.I):
        raise ValueError("bad plain text")
    candidates = row.get("candidates")
    errors = check_spans(text, candidates)
    if errors:
        raise ValueError("candidate " + errors[0])
    if any(c.get("status") not in STATES for c in candidates):
        raise ValueError("invalid candidate status")
    if [bounds(c) for c in candidates if c["status"] == "active"] != list(map(bounds, row["spans"])):
        raise ValueError("active and gold differ")
    masks = row.get("excluded", [])
    if not isinstance(masks, list):
        raise ValueError("invalid exclusions")
    previous = 0
    for mask in masks:
        if (not isinstance(mask, list) or len(mask) != 2 or any(type(n) is not int for n in mask)
                or not previous <= mask[0] < mask[1] <= len(text)):
            raise ValueError("invalid exclusion range")
        if any(c["start"] < mask[1] and c["end"] > mask[0] for c in candidates):
            raise ValueError("excluded candidate")
        previous = mask[1]
    if re.search(r"[^\x00-\u024f]|\r\n", text):
        limits = {0, *(m.end() for m in GRAPHEME.finditer(text))}
        for a, b in [*map(bounds, candidates), *masks]:
            if a not in limits or b not in limits:
                raise ValueError("split grapheme")
    for c in candidates:
        if not phrase_units(c["text"]) or c["text"] != c["text"].strip():
            raise ValueError("empty or untrimmed phrase")
        a, b = bounds(c)
        if (a and text[a-1].isalnum() and text[a].isalnum()) or (b < len(text) and text[b-1].isalnum() and text[b].isalnum()):
            raise ValueError("split word")
    active = " ".join(text[a:b] for a, b in subtract_intervals(len(text), masks))
    return active


@dataclass(slots=True)
class Row:
    key: str
    line: int
    raw: bytes
    data: dict
    body: str
    words: tuple
    context: tuple
    units: int

    @property
    def location(self):
        return f"{self.key}:{self.line}"

    @property
    def family(self):
        return self.data["family_id"]

    @property
    def candidates(self):
        return self.data["candidates"]

    @property
    def actionable(self):
        return bool(self.data["spans"])

    @property
    def language(self):
        return self.data["language"]


def parse(raw, key, line):
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=strict_object, parse_constant=reject_constant)
    active = validate(data, key)
    units = body_units(active)
    if not units:
        raise ValueError("empty active body")
    context = candidate_context(data["text"], data["candidates"])
    return Row(key, line, raw, data, normalized(active), tokens(active), context, units)


def pinned(folder):
    ready = folder / "READY"
    path = folder / "data.jsonl"
    if not ready.is_file():
        raise ValueError("not ready")
    if folder.is_symlink() or ready.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("unexpected input path")
    marker = ready.read_bytes()
    digest = marker.decode("ascii").strip().split()
    data = path.read_bytes()
    if not data or not digest or digest[0].lower() != sha(data):
        raise ValueError("READY mismatch or empty shard")
    files = {p.name: sha(p.read_bytes()) for p in sorted(folder.iterdir())
             if p.is_file() and not p.is_symlink() and p.suffix in (".py", ".txt", ".js", ".mjs", ".ts", ".json", ".csv", ".sh")}
    return data, {"sha256":sha(data), "ready_sha256":sha(marker), "generator_files":files}
