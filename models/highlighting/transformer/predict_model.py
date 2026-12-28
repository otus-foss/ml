"""Token scores and whole-sentence selection in the displayed message."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import regex
import torch
from safetensors.torch import load_file
from torch import nn

from encoding import prepare, tokenize, tokenizer_at, windows
from vendor.network import Model
from vendor.segmentation import (
    _balanced_enclosures,
    _split_paragraphs_in_segment,
    _split_sentences_in_block,
    detect_text_links,
)
from vendor.units import count_units
from vendor.utf16 import merge_intervals

LENGTHS = (0, 40, 75, 80, 150, 160, 300)
DENSITIES = (0.05, 0.08, 0.10)
ROOT = Path(__file__).resolve().parent
SUPPORTED = {"en", "de", "fr", "it", "und"}


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    units: int
    score: float


def load_model(folder):
    dims = json.loads((folder / "training.json").read_text())["dims"]
    with torch.device("meta"):
        model = Model(*dims)
        model.classify = nn.Linear(dims[1], 2)
    tensors = load_file(folder / "model.safetensors")
    scales = [k for k in tensors if k.endswith(".scale")]
    for scale in scales:
        key = scale.removesuffix(".scale")
        tensors[key] = tensors[key].float() * tensors.pop(scale)
    model.load_state_dict(tensors, assign=True)
    return model.eval()


def sentences(body):
    text = body.text
    protected = merge_intervals(body.protected + detect_text_links(text))
    boundaries = {0} | {m.end() for m in regex.finditer(r"\X", text)}
    # Split before applying masks. A hidden clause must never leave an actionable fragment.
    for start, end, _ in _split_paragraphs_in_segment(text, 0, len(text)):
        for a, b in _split_sentences_in_block(text, start, end, protected):
            if not any(l <= a < b <= r for l, r in body.blocks):
                continue
            if (
                a not in boundaries
                or b not in boundaries
                or any(l < a < r or l < b < r for l, r in protected)
            ):
                continue
            phrase = text[a:b]
            if not _balanced_enclosures(phrase) or phrase.endswith((":", ",", ";", "：")):
                continue
            if count_units(phrase) >= 2:
                yield a, b


class Engine:
    def __init__(self, folder):
        self.model = load_model(folder)
        self.tok = tokenizer_at(folder / "tokenizer.model")

    @torch.inference_mode()
    def rank(self, body):
        tokens = tokenize(self.tok, body)
        if not tokens or len(tokens) > 4096:
            return []
        parts = list(windows(tokens))
        sums = defaultdict(float)
        weights = defaultdict(int)
        for offset in range(0, len(parts), 4):
            batch = parts[offset : offset + 4]
            data = nn.utils.rnn.pad_sequence(
                [torch.tensor(w.ids) for w in batch], True, padding_value=-1
            )
            logits = self.model(data.clamp_min(0), data >= 0)
            for part, values in zip(batch, (logits[:, :, 1] - logits[:, :, 0]).tolist()):
                for i, (a, b) in enumerate(part.spans):
                    if a == b or not any(c.isalnum() for c in body.text[a:b]):
                        continue
                    weight = min(i + 1, len(part.spans) - i, 20)
                    sums[a, b] += weight * values[i + 1]
                    weights[a, b] += weight
        points = [(a, b, val / weights[a, b]) for (a, b), val in sums.items()]
        result = []
        for a, b in sentences(body):
            scores = [value for x, y, value in points if a < y and x < b]
            if scores:
                score = sum(scores) / len(scores)
                result.append(Candidate(a, b, count_units(body.text[a:b]), score))
        return result


def select(body, candidates, threshold, density):
    ranked = sorted((c for c in candidates if c.score >= threshold), key=lambda c: (-c.score, c.start))
    selected = []
    used = 0
    for d in DENSITIES:
        cap = body.units * round(100 * d) // 100
        for c in ranked:
            if c.units + used > cap or c in selected or len(selected) >= 4:
                continue
            selected.append(c)
            used += c.units
        if d == density:
            break
    return sorted(body.offsets.cp_range_to_u16(c.start, c.end) for c in selected)


def response(spans, reason, units=0):
    return dict(spans=spans, reason=reason, units=units)


def preflight(record, minimum, density, *, adaptive=False):
    if type(minimum) is not int or minimum not in LENGTHS:
        return None, response([], "off")
    try:
        text = record["text"]
        if (
            not isinstance(text, str)
            or len(text.encode("utf-16-le")) > 32768
            or text.count("\n") >= 512
        ):
            return None, response([], "limit")
        if any(len(record.get(k, [])) > 256 for k in ("links", "excluded", "emphasis")):
            return None, response([], "limit")
        body = prepare(record)
        if body.units < minimum:
            return None, response([], "short", body.units)
        lang = (record.get("lang") or "und").lower().split("-")[0].split("_")[0]
        if lang not in SUPPORTED:
            return None, response([], "unsupported", body.units)
        if not adaptive and body.units * round(density * 100) // 100 < 2:
            return None, response([], "budget", body.units)
        return body, None
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None, response([], "invalid")
