"""Local research runtime. Only current-message candidates can become highlights."""

import re
import sys
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from core import Encoder, count_units
from predict_model import DENSITIES, Candidate, preflight, sentences
from vendor.segmentation import detect_text_links

STATES = ("active", "completed", "withdrawn", "replaced", "redundant", "uncertain")
MAX_WORDS = 12
MAX_CONTEXT = 12
DETECT = 0.20
KEEP = 0.95


def select(body, ranked, density):
    """Reserve room for the best complete phrase. Larger settings retain smaller selections."""
    if density not in DENSITIES:
        raise ValueError("Unsupported highlight amount")
    ranked = sorted(
        (c for c in ranked if 2 <= c.units <= MAX_WORDS),
        key=lambda c: (-c.score, c.start),
    )
    chosen = []
    used = 0
    for amount in DENSITIES:
        limit = body.units * round(amount * 100) // 100
        for c in ranked:
            if chosen and (used + c.units > limit or len(chosen) >= 4):
                continue
            if any(c.start < p.end and p.start < c.end for p in chosen):
                continue
            chosen.append(c)
            used += c.units
        if amount == density:
            break
    return sorted(body.offsets.cp_range_to_u16(c.start, c.end) for c in chosen)


def split(item, minimum=0):
    # The historical preflight has a two-word density floor. Keep its other guards.
    body, reason = preflight(item, minimum, 0.10, adaptive=True)
    if reason:
        return None, []
    spans = []
    for a, b in sentences(body):
        text = body.text[a:b]
        # Only split independent clauses. Keep conditional and coordinated requests together.
        parts = list(re.finditer(r"[^;；]+", text))
        if not all(count_units(p[0]) >= 2 for p in parts) or any(
            l < a + p.end() < r
            for p in parts
            for l, r in body.protected + detect_text_links(body.text)
        ):
            parts = [re.match(r"(?s).*", text)]
        for p in parts:
            left = a + p.start() + len(p[0]) - len(p[0].lstrip())
            right = a + p.start() + len(p[0].rstrip().rstrip(".!?").rstrip())
            if right > left:
                spans.append((left, right))
    return (body, spans) if len(spans) <= 128 else (None, [])


SPEAKERS = ("sender", "me", "other")


def context(row, ordered=False):
    history, later = row.get("history", []), row.get("later", [])
    if len(history) > 5 or len(later) > 4:
        return None
    result = []
    for direction, messages in ((-1, history), (1, later)):
        for position, msg in enumerate(messages):
            role = msg.get("speaker") if isinstance(msg, dict) else None
            if ordered and role is not None and role not in SPEAKERS:
                return None
            body, spans = split({"text": msg} if isinstance(msg, str) else msg)
            if not spans:
                return None
            key = (
                (direction, role, position == len(messages) - 1)
                if ordered
                else direction
            )
            result.extend((key, body.text[a:b]) for a, b in spans)
    return result


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


def evidence(phrases, index, turns, ordered=False):
    focus = phrases[index]
    tokens = words(focus)
    others = set().union(*(words(s) for j, s in enumerate(phrases) if j != index))
    result = []
    siblings = [
        (0.5 if j > index else -0.5, s) for j, s in enumerate(phrases) if j != index
    ]
    if ordered:
        # Preserve turn order. The recurrent head sees the current message between replies.
        before = [t for t in turns if t[0][0] < 0]
        after = [t for t in turns if t[0][0] > 0]
        if len(turns) + len(siblings) > MAX_CONTEXT:
            keep = sorted(
                range(len(siblings)), key=lambda j: -len(tokens & words(siblings[j][1]))
            )[: MAX_CONTEXT - len(turns)]
            siblings = [siblings[j] for j in sorted(keep)]
        sequence = before + [((d, "sender", False), s) for d, s in siblings] + after
    else:
        sequence = [((d, None, False), s) for d, s in turns + siblings]
    for (direction, role, last), msg in sequence:
        shared = tokens & words(msg)
        result.append(
            (
                msg,
                [
                    float(direction),
                    float(focus == msg),
                    len(shared) / max(1, len(tokens)),
                    float(bool(shared - others)),
                    float(bool(shared & others)),
                    float(any(any(c.isdigit() for c in w) for w in shared)),
                ]
                + (
                    [float(role == r) for r in SPEAKERS] + [float(last)]
                    if ordered
                    else []
                ),
            )
        )
    if ordered:
        return result
    return sorted(result, key=lambda x: (x[1][3], x[1][2], x[1][0]), reverse=True)[
        :MAX_CONTEXT
    ]


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector = nn.Sequential(nn.Linear(384, 96), nn.GELU(), nn.Linear(96, 1))
        self.project = nn.Sequential(nn.Linear(384, 64), nn.LayerNorm(64), nn.GELU())
        self.pair = nn.Sequential(nn.Linear(64 * 3 + 6, 80), nn.GELU())
        self.attention = nn.Linear(80, 1)
        self.status = nn.Sequential(
            nn.Linear(144, 80), nn.GELU(), nn.Linear(80, len(STATES))
        )

    def prune(self, current, updates, features, mask):
        q, k = self.project(current), self.project(updates)
        query = q[:, None].expand_as(k)
        pair = self.pair(torch.cat([query, k, query * k, features], -1))
        scores = self.attention(pair).squeeze(-1).masked_fill(~mask, -1e4)
        context = (scores.softmax(1).unsqueeze(-1) * pair * mask.unsqueeze(-1)).sum(1)
        return self.status(torch.cat([q, context], -1))


def batch(rows, vectors, feature_count=6):
    width = max(1, max(len(pairs) for _, pairs in rows))
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    features = torch.zeros(len(rows), width, feature_count)
    mask = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, (_, pairs) in enumerate(rows):
        if pairs:
            ids[i, : len(pairs)] = torch.tensor([j for j, _ in pairs])
            features[i, : len(pairs)] = torch.tensor([f for _, f in pairs])
            mask[i, : len(pairs)] = True
    return vectors[[i for i, _ in rows]], vectors[ids], features, mask


class Reader:
    """One instance per conversation. Pass the complete trusted thread on each update."""

    ordered = False
    model = Heads

    def __init__(self, assets, checkpoint):
        self.encoder = Encoder(Path(assets), 4)
        self.heads = self.model()
        self.heads.load_state_dict(load_file(checkpoint))
        self.heads.eval()
        self.cache = OrderedDict()

    @torch.no_grad()
    def predict(self, row, minimum=150, density=0.08):
        body, spans = split(row, minimum)
        if not spans:
            return []
        return select(
            body,
            [
                candidate
                for candidate, prob in self.proposals(row, body, spans)
                if prob >= KEEP
            ],
            density,
        )

    @torch.no_grad()
    def proposals(self, row, body, spans):
        turns = context(row, self.ordered)
        if turns is None or len(turns) > MAX_CONTEXT:
            return []
        phrases = [body.text[a:b] for a, b in spans]
        names = list(dict.fromkeys(phrases + [s for _, s in turns]))
        try:
            self.cache.update(
                self.encoder.encode([s for s in names if s not in self.cache], [4])[4]
            )
        except OverflowError:
            return []
        vectors = torch.stack([self.cache[s] for s in names])
        while len(self.cache) > 128:
            self.cache.popitem(last=False)
        ids = {s: i for i, s in enumerate(names)}
        scores = (
            self.heads.detector(vectors[[ids[s] for s in phrases]]).flatten().sigmoid()
        )
        proposed = [i for i, score in enumerate(scores) if score >= DETECT]
        if not proposed:
            return []
        rows = [
            (
                ids[phrases[i]],
                [(ids[m], f) for m, f in evidence(phrases, i, turns, self.ordered)],
            )
            for i in proposed
        ]
        active = self.heads.prune(
            *batch(rows, vectors, 10 if self.ordered else 6)
        ).softmax(-1)[:, 0]
        return [
            (
                Candidate(*spans[i], count_units(phrases[i]), float(scores[i] * p)),
                float(p),
            )
            for i, p in zip(proposed, active, strict=True)
        ]
