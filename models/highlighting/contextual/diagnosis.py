"""Analyze only saved predictions. Count cases where old instructions displaced current ones."""

from collections import Counter,defaultdict
from evaluate import read,write,OUT,PREVIOUS,splits,verified,saved
from vendor.import_shards import convert
from vendor.utf16 import Utf16Map,verify_utf16_span
from vendor.units import count_units
from measure import covers,supported
from assess import overlaps
import random


def compare_rows(rows,left,right):
    changes=defaultdict(Counter)
    by_family=defaultdict(Counter)
    for row,a,b in zip(rows,left,right,strict=True):
        assert a["id"]==b["id"]==row["id"]
        if a.get("units",0)<150:
            continue
        budget=a["units"]*8//100
        raw=row["text"]
        offsets=Utf16Map(raw)
        stale=[offsets.cp_range_to_u16(c["start"],c["end"]) for c in row["candidates"]
               if c["status"] in {"withdrawn","completed"}]
        gold=convert(row)[1]
        feasible=sum(count_units(verify_utf16_span(raw,*p)) for p in gold)<=budget and len(gold)<=4
        counts=Counter(messages=1,negative=not gold,facts=len(gold),includes_obsolete=bool(stale))
        for name,out in (("prior_",a),("new_",b)):
            spans=out["spans"]
            assert len(spans)<=4 and spans==sorted(spans)
            assert sum(count_units(verify_utf16_span(raw,*p)) for p in spans)<=budget
            hits=sum(any(covers(p,g) for p in spans) for g in gold)
            wrong=sum(any(overlaps(p,s) for s in stale) for p in spans)
            counts.update({name+k:v for k,v in dict(stale_marks=wrong,stale_messages=bool(wrong),
                stale_no_current=bool(wrong and gold and not hits),false_alarms=bool(not gold and spans),
                selected=len(spans),correct_marks=sum(supported(p,gold) for p in spans),
                found=hits,all_facts=bool(gold and hits==len(gold))).items()})
        old=counts["prior_stale_messages"]
        new=counts["new_stale_messages"]
        counts.update(added_stale=bool(new and not old),removed_stale=bool(old and not new),
                      both_stale=bool(old and new))
        by_family[row["family_id"]].update(counts)
        for key in ("total",row["language"],"negative" if not gold else "all_fit" if feasible else "over_budget",
                    "mixed" if stale and gold else "other"):
            changes[key].update(counts)
    rng=random.Random(1729)
    keys=sorted(by_family)
    deltas=[]
    for _ in range(1000):
        sample=[by_family[k] for k in rng.choices(keys,k=len(keys))]
        deltas.append(sum(x["new_stale_messages"]-x["prior_stale_messages"] for x in sample)/
                      sum(x["messages"] for x in sample))
    return dict(counts=changes,stale_message_rate_delta=[sorted(deltas)[i] for i in (25,975)])


def audit():
    verified()
    rows=splits()["dev"]
    output={}
    for key,prior,current in (("frozen",PREVIOUS/"compact",OUT),("common",OUT/"prior050",OUT/"contextual050")):
        paired=compare_rows(rows,saved(prior),saved(current))
        for tag,model in (("prior_",prior),("new_",current)):
            score=read(model/"dev.json")["scores"]["150/8"]
            for field,source in (("stale_marks","stale"),("found","found"),("correct_marks","supported"),
                                 ("false_alarms","false_alarms"),("selected","selected")):
                assert paired["counts"]["total"][tag+field]==score[source]
        output[key]=paired
        print(key,paired["counts"]["total"],paired["stale_message_rate_delta"])
    write(OUT/"diagnosis.json",output)


if __name__=="__main__":
    audit()
