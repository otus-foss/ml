"""Check frozen results and locate losses from proposal limits and stale requests."""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys

from core import HERE, SEED, write, read, propose, torch, preflight, LENGTHS, DENSITIES
from experiment import verify, ARMS
from samples import load_splits, describe, record, docs
from core import tokenizer_at
from vendor.units import count_units
from vendor.import_shards import convert
from measure import covers, supported
from assess import overlaps

def boundaries():
    checks = 0
    for units in sorted({n+d for n in LENGTHS for d in (-1,0,1) if n+d>=0}):
        prefix = "📚 Old note. "
        end = len(prefix.encode("utf-16-le"))//2
        item = dict(text=prefix+"word "*units,excluded=[[0,end]])
        for minimum in LENGTHS:
            for density in DENSITIES:
                body,stop = preflight(item,minimum,density)
                if units<minimum:
                    assert stop["reason"]=="short" and stop["units"]==units
                elif units*round(density*100)//100<2:
                    assert stop["reason"]=="budget" and stop["units"]==units
                else:
                    assert stop is None and body.units==units
                checks += 1
        assert preflight(item, None,.08)[1]["reason"]=="off"
        checks += 1
    return checks


def attainable(body, spans, gold):
    # Bound recall with the existing sentence proposals, even with perfect rankings.
    budget = body.units * 8 // 100
    usable = []
    for a,b in spans:
        p = body.offsets.cp_range_to_u16(a,b)
        facts = sum(covers(p,g) for g in gold)
        if facts:
            usable.append((count_units(body.text[a:b]),facts))
    return max(sum(n for _,n in combo)
               for k in range(min(4,len(usable))+1)
               for combo in combinations(usable,k) if sum(w for w,_ in combo)<=budget)

def verify_rows(rows,outputs,summary):
    stats = {name:Counter() for name in ARMS}
    data = Counter()
    raw,active = [],[]
    for i,row in enumerate(rows):
        body,spans,_ = propose(record(row))
        raw.append(count_units(row["text"]))
        data["supplied_masks"] += "excluded" in row
        if body is None:
            data["skipped"] += 1
            continue
        active.append(body.units)
        data["changed_word_count"] += raw[-1]!=body.units
        if body.units < 150:
            continue
        gold = convert(row)[1]
        stale = [body.offsets.cp_range_to_u16(c["start"],c["end"]) for c in row["candidates"]
                 if c["status"] in {"completed","withdrawn"}]
        data.update(eligible=1,with_stale=bool(stale),with_both=bool(stale and gold),
                    obligations=len(gold),upper_bound=attainable(body,spans,gold))
        for name,records in outputs.items():
            result = records[i]
            assert result["id"]==row["id"] and result["units"]==body.units
            chosen = result["spans"]
            assert all(p in [body.offsets.cp_range_to_u16(a,b) for a,b in spans] for p in chosen)
            wrong = sum(any(overlaps(p,s) for s in stale) for p in chosen)
            hit = sum(any(covers(p,g) for p in chosen) for g in gold)
            stats[name].update(selected=len(chosen),supported=sum(supported(p,gold) for p in chosen),
                found=hit,stale=wrong,stale_messages=bool(wrong),stale_on_negative=bool(wrong and not gold),
                stale_without_current=bool(wrong and gold and not hit),
                stale_plus_current=bool(wrong and hit),false_alarms=bool(not gold and chosen))
    for name,stats_ in stats.items():
        primary = summary[name]["primary"]
        assert data["eligible"]==primary["messages"] and data["obligations"]==primary["obligations"]
        assert data["upper_bound"]>=primary["found"]
        for key in ("selected","supported","found","stale","false_alarms"):
            assert stats_[key]==primary[key]
    return dict(counts=data,raw_median=statistics.median(raw),active_median=statistics.median(active),arms=stats)

def memory(arm,records):
    # Load one model per clean process. Keep the dataset out of the measurements.
    code = """
import json, sys, time
from core import Predictor, Path, torch
torch.set_num_threads(1)
rows = json.load(sys.stdin)
def peak():
    return int(next(s for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("VmHWM:")).split()[1])
before = peak()
start = time.perf_counter()
engine = Predictor(Path(sys.argv[1]))
loaded = peak()
first = engine.predict(rows[0])
first_ms = (time.perf_counter()-start)*1000
answers = [first]+[engine.predict(r) for r in rows[1:]]
print(json.dumps(dict(before_kib=before,loaded_kib=loaded,peak_kib=peak(),first_including_load_ms=first_ms,
                      spans=[a["spans"] for a in answers])))
"""
    result = subprocess.run([sys.executable,"-c",code,str(arm)],input=json.dumps(records),
                            text=True,capture_output=True,check=True)
    return json.loads(result.stdout)

def sample_audit(splits,plan,out):
    tok = tokenizer_at(HERE/"assets/tokenizer.model")
    train = docs(splits["fit"][:plan["fit"]["n"]],tok)
    audit = {}
    for name in ("fit","compact_small","cal"):
        group = docs(splits["cal"][:plan["cal"]["n"]],tok) if name=="cal" else train[:plan[name]["n"]]
        usable = [d.row for d in group if d.spans]
        if name!="cal":
            models = ["compact","medium"] if name=="fit" else [name]
            for arm in models:
                assert len(usable)==read(out/arm/"fit.json")["usable_rows"]
        summary = describe(usable)
        del summary["ids"]
        audit[name]=dict(usable=summary,reasons=Counter(d.reason for d in group),
                         eligible=sum(d.body is not None and d.body.units>=150 for d in group))
    return audit


def main():
    torch.set_num_threads(1)
    out = Path(sys.argv[1]).resolve()
    assert out.is_relative_to(HERE)
    frozen = verify(out)
    plan = read(out/"plan.json")
    splits = load_splits(frozen["manifest"])
    for role in ("fit","cal","dev","compact_small"):
        sample = splits["fit" if role=="compact_small" else role][:plan[role]["n"]]
        assert describe(sample)==plan[role]
    rows = splits["dev"][:plan["dev"]["n"]]
    sample_counts = sample_audit(splits,plan,out)
    print(sample_counts,flush=True)
    del splits
    outputs = {name:list(map(json.loads,(out/name/"outputs.jsonl").read_bytes().splitlines())) for name in ARMS}
    audit = verify_rows(rows,outputs,read(out/"results.json"))
    audit["sample_counts"] = sample_counts
    audit["length_checks"] = boundaries()
    print(audit,flush=True)
    ids = [i for i,r in enumerate(outputs["compact"]) if r.get("units",0)>=150]
    random.Random(SEED).shuffle(ids)
    ids = ids[:25]
    for name in ARMS:
        result = memory(out/name,[record(rows[i]) for i in ids])
        assert result.pop("spans")==[outputs[name][i]["spans"] for i in ids]
        print(name,result,flush=True)
        audit["arms"][name]["memory"] = result
    write(out/"audit.json",audit)
    print(audit)

if __name__=="__main__":
    main()
