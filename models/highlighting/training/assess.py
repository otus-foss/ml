"""Calibration and development metrics. Only text-derived inputs reach the classifier."""

from collections import Counter,defaultdict
from core import (torch, STATES, LENGTHS, DENSITIES, classify, ranks, select,
                  json, write)
from measure import stats, finish, supported, covers, ratio
from vendor.import_shards import convert


@torch.no_grad()
def predictions(docs,head,vectors):
    results = [([],[],[]) for _ in docs]
    usable = [i for i,doc in enumerate(docs) if doc.spans]
    for pos in range(0,len(usable),64):
        batch = usable[pos:pos+64]
        features = [docs[i].features(vectors) for i in batch]
        for i,(detect,state) in zip(batch,classify(head,features),strict=True):
            doc = docs[i]
            results[i] = (ranks(doc.body,doc.spans,detect,state),detect,state)
    return results


def annotations(doc):
    rec,gold = convert(doc.row)
    candidates = doc.row["candidates"]
    origin = [(c["start"],c["end"]) for c in candidates if c["status"]=="active"]
    assert sorted(origin)==[(s["start"],s["end"]) for s in doc.row["spans"]]
    ranges = []
    if doc.body is not None:
        for c in candidates:
            a,b = c["start"],c["end"]
            assert doc.body.text[a:b]==c["text"] and c["status"] in STATES
            offsets = doc.body.offsets
            ranges.append((c["status"],[offsets.cp_to_u16(a),offsets.cp_to_u16(b)]))
    return gold,ranges,rec.get("excluded",[])


def overlaps(p,g):
    return p[0]<g[1] and g[0]<p[1]


def status_counts(pred,annotations):
    categories = [{s for s,g in annotations if overlaps(p,g)} for p in pred]
    return Counter(stale=sum(bool(k & {"completed","withdrawn"}) for k in categories),
                   completed=sum("completed" in k for k in categories),
                   withdrawn=sum("withdrawn" in k for k in categories),
                   ambiguous=sum("ambiguous" in k for k in categories))


def calibrate(docs,results):
    ready = [(d.body,r[0],*annotations(d)[:2]) for d,r in zip(docs,results,strict=True)
             if d.body is not None and d.body.units>=150]
    sweep = []
    for point in range(0,101):
        cut = point/100
        count = Counter(selected=0,supported=0,found=0,obligations=0,stale=0,negative=0,false_alarms=0)
        for body,ranked,gold,ann in ready:
            chosen = select(body,ranked,cut,.08)
            count.update(selected=len(chosen),supported=sum(supported(s,gold) for s in chosen),
                         found=sum(any(covers(s,g) for s in chosen) for g in gold),obligations=len(gold),
                         negative=not gold,false_alarms=not gold and bool(chosen))
            count.update(status_counts(chosen,ann))
        ok = count["selected"]>=20 and 100*count["supported"]>=95*count["selected"]
        sweep.append(dict(cut=cut,qualified=ok,precision=ratio(count["supported"],count["selected"]),**count))
    valid = [entry for entry in sweep if entry["qualified"]]
    choice = max(valid,key=lambda r:(r["found"],-r["stale"],r["precision"],r["cut"])) if valid else sweep[50]
    return dict(choice=choice,sweep=sweep,eligible=len(ready))


def per_status(doc,result,candidates,selected,diagnosis):
    ranks_,identity,states = result
    intervals = [doc.body.offsets.cp_range_to_u16(c.start,c.end) for c in ranks_]
    for label,g in candidates:
        matched = [j for j,p in enumerate(intervals) if supported(p,[g])]
        group = diagnosis[label]
        group.update(total=1,proposed=bool(matched),selected=any(overlaps(p,g) for p in selected))
        if matched:
            j = matched[0]
            state = STATES[max(range(len(STATES)),key=states[j].__getitem__)]
            group.update(detected=identity[j]>=.5,classified_correctly=state==label,
                         active_before_budget=ranks_[j].score>=0)
            group["as_"+state]+=1


def selection_metrics(body,chosen,gold,candidates,pct,excluded):
    status = stats(body,chosen,gold,pct,excluded)
    status.update(status_counts(chosen,candidates))
    return status


def report(folder,docs,results,cutoff,calibrated):
    totals = defaultdict(Counter)
    diagnosis = defaultdict(Counter)
    strata = defaultdict(set)
    bins = defaultdict(Counter)
    reasons = Counter()
    changes = defaultdict(Counter)
    losses = []
    outputs = []
    for doc,result in zip(docs,results,strict=True):
        body = doc.body
        reasons[doc.reason]+=1
        row = doc.row
        if body is None:
            outputs.append(dict(id=row["id"],reason=doc.reason,spans=[]))
            continue
        gold,candidates,excluded = annotations(doc)
        ranked,det,state = result
        previous = []
        for density in DENSITIES:
            pct = round(density*100)
            chosen = select(body,ranked,cutoff,density)
            assert all(span in chosen for span in previous)
            status = selection_metrics(body,chosen,gold,candidates,pct,excluded)
            for minimum in LENGTHS:
                if body.units>=minimum:
                    totals[f"{minimum}/{pct}"].update(status)
            if body.units>=150:
                added = [s for s in chosen if s not in previous]
                changes[pct].update(unchanged=not added,added=len(added),
                                    supported=sum(supported(s,gold) for s in added))
                changes[pct].update(status_counts(added,candidates))
            previous = chosen
            if pct!=8:
                continue
            outputs.append(dict(id=row["id"],units=body.units,reason=doc.reason,
                                spans=chosen if body.units>=150 else []))
            if body.units<150:
                continue
            lang,family = row["language"],row["family_id"]
            strata[lang+("/pos" if gold else "/neg")].add(family)
            for key in ["lang/"+lang,"family/"+family,"source/"+family.split("-")[0],"band/"+("150-299" if body.units<300 else "300+")]:
                totals[key].update(status)
            fixed = select(body,ranked,.5,.08)
            totals["common_0.50"].update(selection_metrics(body,fixed,gold,candidates,8,excluded))
            per_status(doc,result,candidates,chosen,diagnosis)
            for c,a,p in zip(ranked,det,state,strict=True):
                raw = a*p[1]
                target = int(supported(body.offsets.cp_range_to_u16(c.start,c.end),gold))
                bins[min(int(10*raw),9)].update(n=1,expected=raw,observed=target,square=(raw-target)**2)
            for p in chosen:
                if not supported(p,gold) or status_counts([p],candidates)["stale"]:
                    losses.append(dict(id=row["id"],range=p,
                        status=[label for label,g in candidates if overlaps(p,g)]))
    scores = {k:finish(v) for k,v in totals.items()}
    primary = scores.get("150/8",{})
    family_counts = {l+"/"+part:len(strata[l+"/"+part]) for l in ("en","de","fr","it") for part in ("pos","neg")}
    gates = dict(calibration=calibrated,precision=(primary.get("precision") or 0)>=.95,
                 recall=(primary.get("recall") or 0)>=.60,
                 negative_abstention=(primary.get("negative_abstention") or 0)>=.95,
                 safe=all(not (totals[f"0/{p}"]["stale"] or totals[f"0/{p}"]["leaked"] or
                               totals[f"0/{p}"]["partial"]) for p in (5,8,10)),
                 support=min(family_counts.values())>=50)
    n = sum(b["n"] for b in bins.values())
    details = dict(scores=scores,diagnosis=diagnosis,changes=changes,families=family_counts,
                   input_reasons=reasons,threshold=cutoff,gates=gates,clear=all(gates.values()),
                   reliability=dict(bins=bins,brier=ratio(sum(b["square"] for b in bins.values()),n),
                       ece=ratio(sum(abs(b["observed"]-b["expected"]) for b in bins.values()),n)))
    write(folder/"dev.json",details)
    write(folder/"errors.json",losses)
    with (folder/"outputs.jsonl").open("x") as f:
        for r in outputs:
            print(json.dumps(r,separators=(",",":")),file=f)
    return primary,gates
