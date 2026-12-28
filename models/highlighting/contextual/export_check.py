"""Measure changes from quantizing the two trained layers at the frozen threshold."""

from collections import Counter
from evaluate import OUT,verified,splits,write,read,Runtime,encode_record,record
from shared import load_file,torch,select
from assess import annotations,status_counts
from measure import supported,covers


def compare():
    torch.set_num_threads(6)
    verified()
    reference=Runtime(OUT)
    reference.top.load_state_dict(load_file(OUT/"epoch10.safetensors"))
    model=Runtime(OUT)
    counts=Counter()
    rows=splits()["cal"]
    for start in range(0,len(rows),128):
        batch=rows[start:start+128]
        examples=[encode_record(record(row),model.tok) for row in batch]
        a,b=reference.score(examples),model.score(examples)
        for row,ex,old,new in zip(batch,examples,a,b,strict=True):
            doc=ex.document
            if doc.body is None or doc.body.units<150:
                continue
            doc.row=row
            gold,states,_=annotations(doc)
            left,right=[select(doc.body,s[0],model.cut,.08) for s in (old,new)]
            counts.update(n=1,changed=left!=right)
            for name,chosen in (("raw",left),("packed",right)):
                counts[name+"_selected"]+=len(chosen)
                counts[name+"_supported"]+=sum(supported(p,gold) for p in chosen)
                counts[name+"_found"]+=sum(any(covers(p,g) for p in chosen) for g in gold)
                counts[name+"_stale"]+=status_counts(chosen,states)["stale"]
    cal=read(OUT/"cal.json")
    assert counts["n"]==cal["eligible"]
    for f in ("selected","supported","found","stale"):
        assert counts["packed_"+f]==cal["choice"][f]
    print(counts)
    write(OUT/"export_check.json",counts)


if __name__=="__main__":
    compare()
