"""Fit detection first. The pruner only sees frozen detector proposals at inference."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from pipeline import DETECT, KEEP, STATES, Heads


def tensors(samples):
    # Padding has no vote in the attention pool.
    width = max(len(p) for _, p, _ in samples)
    pad = (0, [0.0] * 6)
    x, ids, features, mask, labels = [], [], [], [], []
    for i, pairs, label in samples:
        x.append(i)
        j, f = zip(*(pairs + [pad] * (width - len(pairs))))
        ids.append(j)
        features.append(f)
        mask.append(len(pairs))
        labels.append(label)
    return (
        torch.tensor(x),
        torch.tensor(ids),
        torch.tensor(features),
        torch.arange(width)[None] < torch.tensor(mask)[:, None],
        torch.tensor(labels),
    )


def samples(folder, split):
    with (folder / "examples.jsonl").open() as source:
        for line in source:
            role, _, _, rows = json.loads(line)
            if role == split:
                yield from rows


def forward(model, data, v, index):
    x, ids, f, mask, _ = data
    return model.prune(v[x[index]], v[ids[index]], f[index], mask[index])


@torch.no_grad()
def measure(model, data, v):
    x, _, _, _, y = data
    detected = model.detector(v[x]).flatten().sigmoid() >= DETECT
    logits = torch.cat(
        [forward(model, data, v, ix) for ix in torch.arange(len(x)).split(1024)]
    )
    p = logits.softmax(-1)[:, 0]
    live = y == 0
    result = {
        "active": int(live.sum()),
        "proposed_active": int((detected & live).sum()),
        "proposed": int(detected.sum()),
    }
    for threshold in (0.5, KEEP):
        selected = detected & (p >= threshold)
        result[str(threshold)] = {
            name: int((selected & (y == i)).sum()) for i, name in enumerate(STATES)
        }
        result[str(threshold)]["background"] = int((selected & (y < 0)).sum())
    return result


def train(folder):
    torch.manual_seed(1729)
    model = Heads()
    v = load_file(folder / "vectors.safetensors")["vectors"]
    fit = tensors(list(samples(folder, "fit")))
    cal = tensors(list(samples(folder, "cal")))
    x, _, _, _, y = fit
    optimizer = torch.optim.AdamW(model.detector.parameters(), lr=0.002)
    for _ in range(4):
        for ix in torch.randperm(len(y)).split(1024):
            logits = model.detector(v[x[ix]]).flatten()
            loss = F.binary_cross_entropy_with_logits(
                logits, (y[ix] >= 0).float(), pos_weight=torch.tensor(2.0)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.detector.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.002
    )
    # Treat background proposals as abstentions for the second head.
    targets = torch.where(y < 0, STATES.index("uncertain"), y)
    for epoch in range(8):
        for ix in torch.randperm(len(y)).split(1024):
            loss = F.cross_entropy(forward(model, fit, v, ix), targets[ix])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print(epoch + 1, measure(model, cal, v), flush=True)
    path = folder / "heads.safetensors"
    save_file(model.state_dict(), path)
    print(
        "frozen",
        hashlib.sha256(path.read_bytes()).hexdigest(),
        path.stat().st_size,
        flush=True,
    )
    check = Heads()
    check.load_state_dict(load_file(path))
    assert measure(check, cal, v) == measure(model, cal, v)
    print("dev", measure(check, tensors(list(samples(folder, "dev"))), v), flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]))
