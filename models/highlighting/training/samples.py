"""Use only the validated splits. Sample independently of labels in fixed four-language blocks."""

from collections import defaultdict,Counter
from dataclasses import dataclass
import random
import json
import hashlib
from core import HERE, SEED, STATES, check, read, propose, torch
from vendor.import_shards import convert

LANGS = ("en","de","fr","it")
QUALITY = HERE.parents[2] / "datasets/highlighting/quality"


def seed(value):
    return int(hashlib.sha256((str(SEED)+value).encode()).hexdigest(),16)


def balanced(rows):
    groups = {k:defaultdict(list) for k in LANGS}
    for r in rows:
        groups[r["language"]][r["family_id"]].append(r)
    streams = []
    for lang,families in groups.items():
        for name,items in families.items():
            random.Random(seed(name+lang)).shuffle(items)
        order = sorted(families,key=lambda name:seed(lang+name))
        stream = []
        while order:
            for family in order:
                stream.append(families[family].pop())
            order = [f for f in order if families[f]]
        streams.append(stream)
    return [row for block in zip(*streams) for row in block]


def load_splits(pin):
    if not __debug__ or len(pin)!=64:
        raise ValueError("A full validation manifest SHA-256 is required")
    file = QUALITY / "manifest.json"
    check(file,pin)
    manifest = read(file)
    seen,assigned = set(),{}
    splits = {}
    for role in ("fit","cal","dev"):
        part = manifest["splits"][role]
        path = QUALITY/(role+".jsonl")
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==part["sha256"]
        data = list(map(json.loads,raw.splitlines()))
        assert len(data)==part["rows"]
        for row in data:
            assert row["split"]=="train" and row["language"] in LANGS
            assert row["id"] not in seen
            seen.add(row["id"])
            assert assigned.setdefault(row["family_id"],role)==role
        splits[role] = balanced(data)
        assert len(splits[role])>=4
    return splits


@dataclass
class Document:
    row:dict
    body:object
    spans:list
    text:list
    reason:str

    def features(self,vectors):
        return torch.stack([vectors[t] for t in self.text])


def record(row):
    # No gold information or routing metadata crosses the predictor boundary.
    item = dict(text=row["text"],id="",language="und",spans=[])
    if "excluded" in row:
        item["excluded"]=row["excluded"]
    rec,_=convert(item)
    return {k:v for k,v in rec.items() if k in ("text","excluded")}


def docs(rows,tokenizer):
    output = []
    for row in rows:
        body,spans,stop = propose(record(row))
        text = [body.text[a:b] for a,b in spans]
        if any(len(t)>400 and len(tokenizer.encode("query: "+t))>510 for t in text):
            spans,text,stop=[],[],dict(reason="limit")
        output.append(Document(row,body,spans,text,stop["reason"] if stop else "ok"))
    return output


def targets(doc):
    # Incomplete or mixed annotations cannot yield a safe whole-sentence positive.
    labels = []
    for a,b in doc.spans:
        matches = [c for c in doc.row["candidates"] if a<c["end"] and c["start"]<b]
        if not matches:
            labels.append(-1)
            continue
        if len(matches)>1:
            labels.append(STATES.index("ambiguous"))
            continue
        c = matches[0]
        complete = a<=c["start"] and c["end"]<=b and 2*(c["end"]-c["start"])>=b-a
        labels.append(STATES.index(c["status"] if complete else "ambiguous"))
    return torch.tensor(labels,dtype=torch.long)


def describe(rows):
    return dict(n=len(rows),families=len({r["family_id"] for r in rows}),
                languages=Counter(r["language"] for r in rows),
                unique=len({r["text"] for r in rows}),
                ids=[r["id"] for r in rows])
