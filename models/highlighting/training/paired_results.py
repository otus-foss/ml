"""Compare fixed development outputs by family and verify direct runtime parity."""

from collections import Counter,defaultdict
from pathlib import Path
import argparse
import json
import math
from itertools import combinations
import random
import statistics
import time

from core import Predictor, SEED, HERE, write, read, torch
from experiment import verify, ARMS
from samples import load_splits, describe, record
from vendor.import_shards import convert
from measure import supported
from vendor.utf16 import Utf16Map
from vendor.units import count_units


def difference(a,b,rows):
    changed = Counter()
    for row,left,right in zip(rows,a,b,strict=True):
        assert row["id"]==left["id"]==right["id"]
        if left.get("units",0)<150:
            continue
        gold = convert(row)[1]
        old,new = (set(map(tuple,d["spans"])) for d in (left,right))
        changed.update(messages=1,changed=old!=new,added_supported=sum(supported(p,gold) for p in new-old),
                       added_wrong=sum(not supported(p,gold) for p in new-old),
                       removed_supported=sum(supported(p,gold) for p in old-new),
                       removed_wrong=sum(not supported(p,gold) for p in old-new))
    return changed


def paired(a,b):
    rng = random.Random(SEED)
    labels = sorted(k for k in a["scores"] if k.startswith("family/"))
    assert set(labels)=={k for k in b["scores"] if k.startswith("family/")}
    deltas = defaultdict(list)
    for _ in range(1000):
        draw = rng.choices(labels,k=len(labels))
        for metric,num,den in (("recall","found","obligations"),("precision","supported","selected")):
            counts = [(sum(d["scores"][k][num] for k in draw),sum(d["scores"][k][den] for k in draw))
                      for d in (a,b)]
            if all(n for _,n in counts):
                p,q = [v/n for v,n in counts]
                deltas[metric].append(q-p)
    return {k:dict(replicates=len(v),low=sorted(v)[int(.025*len(v))],
                   high=sorted(v)[int(.975*len(v))]) for k,v in deltas.items()}


def runtime(out,rows,outputs):
    ids=[i for i,r in enumerate(outputs["compact"]) if r.get("units",0)>=150]
    random.Random(SEED).shuffle(ids)
    runners,load,timings = {},{},defaultdict(list)
    mismatch = Counter()
    for name in ("compact","medium"):
        start = time.perf_counter()
        runners[name] = Predictor(out/name)
        load[name] = (time.perf_counter()-start)*1000
    for n,i in enumerate(ids[:25]):
        current = record(rows[i])
        for name in list(runners)[::1 if n%2==0 else -1]:
            start=time.perf_counter()
            actual=runners[name].predict(current)
            timings[name].append((time.perf_counter()-start)*1000)
            mismatch[name]+=actual["spans"]!=outputs[name][i]["spans"]
    return {key:dict(n=len(values),load_ms=load[key],first_ms=values[0],mismatches=mismatch[key],
                     median_ms=statistics.median(values[1:] or values),
                     warm_p95_ms=sorted(values[1:] or values)[math.ceil(.95*max(1,len(values)-1))-1],
                     over150=sum(t>150 for t in values)) for key,values in timings.items()}


def reversals(rows,outputs):
    """Group only after inference. Score a pair only when either full answer fits."""
    states = defaultdict(lambda:defaultdict(list))
    stale = {"completed","withdrawn"}
    for row,result in zip(rows,outputs,strict=True):
        if result.get("units",0)<150:
            continue
        items=row["candidates"]
        for a,b in combinations(items,2):
            if a["text"]==b["text"] or {a["status"],b["status"]} & stale == set():
                continue
            if "active" not in (a["status"],b["status"]):
                continue
            if max(count_units(a["text"]),count_units(b["text"]))>result["units"]*8//100:
                continue
            key=(row["family_id"],row["language"],a["text"],b["text"])
            active=int(b["status"]=="active")
            offsets=Utf16Map(row["text"])
            hits=tuple(i for i,c in enumerate((a,b))
                       if any(supported(p,[offsets.cp_range_to_u16(c["start"],c["end"])])
                              for p in result["spans"]))
            states[key][active].append(hits)
    counts=Counter()
    for group in states.values():
        if not group[0] or not group[1]:
            continue
        counts["phrase_pairs"]+=1
        for x,y in zip(group[0],group[1]):
            counts.update(pairs=1,changed=x!=y,correct_both=x==(0,) and y==(1,),
                          missed_both=not x and not y,obsolete_selected=1 in x or 0 in y)
    return counts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    out=parser.parse_args().out.resolve()
    assert out.is_relative_to(HERE)
    torch.set_num_threads(1)
    freeze=verify(out)
    plan=read(out/"plan.json")
    rows=load_splits(freeze["manifest"])["dev"][:plan["dev"]["n"]]
    assert describe(rows)==plan["dev"]
    results={name:read(out/name/"dev.json") for name in ARMS}
    outputs={name:list(map(json.loads,(out/name/"outputs.jsonl").read_bytes().splitlines())) for name in ARMS}
    summary={}
    for left,right in [("compact","medium"),("compact_small","compact")]:
        a,b=results[left],results[right]
        summary[left+"_to_"+right]=dict(bootstrap=paired(a,b),changes=difference(outputs[left],outputs[right],rows),
             at_precision_target=all(d["gates"]["precision"] and d["gates"]["calibration"] for d in (a,b)))
    summary["status_swaps"]={key:reversals(rows,values) for key,values in outputs.items()}
    summary["single_thread_host"]=runtime(out,rows,outputs)
    print(summary,flush=True)
    write(out/"comparison.json",summary)


if __name__=="__main__":
    main()
