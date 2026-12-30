"""Check request status in chronological order with account-relative speaker roles."""

import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from corpus import DATA, partition
from pipeline import (
    MAX_CONTEXT,
    STATES,
    Encoder,
    Reader,
    batch,
    context,
    evidence,
    split,
)


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(384))
        self.register_buffer("spread", torch.ones(384))

    def forward(self, x):
        return ((x - self.center) / self.spread).clamp(-6, 6)


class Timeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector = nn.Sequential(
            Normalize(),
            nn.Dropout(0.2),
            nn.Linear(384, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.project = nn.Sequential(
            Normalize(),
            nn.Dropout(0.15),
            nn.Linear(384, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )
        self.sequence = nn.GRU(48 * 3 + 10, 64, batch_first=True)
        self.status = nn.Linear(112, len(STATES))

    def prune(self, current, updates, features, mask):
        q, k = self.project(current), self.project(updates)
        query = q[:, None].expand_as(k)
        seq, _ = self.sequence(torch.cat([query, k, query * k, features * 3], -1))
        lengths = mask.sum(1)
        last = seq[torch.arange(len(q)), (lengths - 1).clamp_min(0)]
        return self.status(torch.cat([q, last * (lengths > 0)[:, None]], -1))


class OrderedReader(Reader):
    ordered = True
    model = Timeline


def authored(path):
    name = path.stem
    for i, line in enumerate(path.read_text().splitlines(), 1):
        lang, marked, a, b, x, y = line.split("\t")
        if (
            marked.count("[") != 1
            or marked.count("]") != 1
            or [x, y].count("active") != 1
            or a == b
        ):
            raise ValueError((name, i))
        left, phrase, right = marked.replace("]", "[").split("[")
        for replies, status in ((a, x), (b, y)):
            later = []
            for turn in replies.split("~"):
                speaker, text = turn.split("|", 1)
                later.append({"speaker": speaker, "text": text})
            yield {
                "text": left + phrase + right,
                "lang": lang,
                "later": later,
                "group": f"{name}-{i}",
                "candidates": [
                    {"start": len(left), "end": len(left + phrase), "status": status}
                ],
            }


def training():
    for name in ("life", "work", "reversals"):
        for i, row in enumerate(authored(DATA / f"{name}.tsv")):
            yield row
            if i % 2 == 0:
                yield dict(
                    row,
                    later=[],
                    candidates=[dict(row["candidates"][0], status="active")],
                )
    # Retain whole groups of multi-request conversations from the original fit split.
    for role, row in partition():
        if (
            role == "fit"
            and int(hashlib.sha256(row["group"].encode()).hexdigest(), 16) % 100 == 0
        ):
            yield row


def features(rows):
    names = {}

    def idx(s):
        return names.setdefault(s, len(names))

    samples = []
    for row in rows:
        body, spans = split(row)
        turns = context(row, True)
        targets = {
            (c["start"], c["end"]): STATES.index(c["status"]) for c in row["candidates"]
        }
        if (
            turns is None
            or len(turns) > MAX_CONTEXT
            or not targets.keys() <= set(spans)
        ):
            raise ValueError(row["group"])
        phrases = [body.text[a:b] for a, b in spans]
        for i, p in enumerate(phrases):
            pairs = [(idx(s), f) for s, f in evidence(phrases, i, turns, True)]
            samples.append(
                (
                    idx(p),
                    pairs,
                    targets.get(spans[i], -1),
                    row["group"].startswith(("life-", "work-", "reversals-")),
                )
            )
    return list(names), samples


def fit(assets, folder):
    torch.manual_seed(1729)
    rows = list(training())
    names, samples = features(rows)
    print(
        len(rows),
        "threads",
        len(names),
        "phrases",
        len(samples),
        "examples",
        flush=True,
    )
    encoded = Encoder(assets, 4).encode(names, [4])[4]
    v = torch.stack([encoded[s] for s in names])
    model = Timeline()
    for norm in (model.detector[0], model.project[0]):
        norm.center.copy_(v.mean(0))
        norm.spread.copy_(v.std(0).clamp_min(0.0001))
    y = torch.tensor([s[2] for s in samples])
    target = torch.where(y < 0, STATES.index("uncertain"), y)
    weights = torch.tensor([6.0 if s[3] else 1.0 for s in samples])
    data = batch([(i, pairs) for i, pairs, _, _ in samples], v, 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for epoch in range(25):
        for ix in torch.randperm(len(y)).split(128):
            current, updates, f, mask = (t[ix] for t in data)
            detect = F.binary_cross_entropy_with_logits(
                model.detector(current).flatten(),
                (y[ix] >= 0).float(),
                pos_weight=torch.tensor(2.0),
                reduction="none",
            )
            status = F.cross_entropy(
                model.prune(current, updates, f, mask), target[ix], reduction="none"
            )
            loss = ((detect + status) * weights[ix]).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    path = folder / "timeline.safetensors"
    if path.exists():
        raise FileExistsError(path)
    save_file(model.state_dict(), path)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size)


if __name__ == "__main__":
    fit(*map(Path, sys.argv[1:]))
