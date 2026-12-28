import time
from shared import *
from windows import features,training_input
from collections import Counter
import json

def prepare(out):
    started=time.monotonic()
    data=splits()
    out.mkdir()
    write(out/"sample.json",dict(manifest=PIN,pins={s:digest(HERE/s) for s in ("prepare_fit.py","shared.py","windows.py")},
          **{role:describe(rows) for role,rows in data.items()}))
    encoder=Encoder(ASSETS,4)
    rows=data["fit"]
    count=Counter()
    with (out/"fit.jsonl").open("x") as stream:
        for offset in range(0,len(rows),512):
            group=[training_input(r,encoder.tok) for r in rows[offset:offset+512]]
            vectors=features(encoder.net,group)
            for i,(ex,x) in enumerate(zip(group,vectors,strict=True),offset):
                doc=ex.document
                count[doc.reason]+=1
                if x is None:
                    continue
                count.update(tokens=len(ex.ids),pooled=len(x),windows=int(len(ex.ids)>510))
                print(json.dumps(dict(i=i,index=ex.index,target=targets(doc).tolist(),spans=doc.spans,n=len(x))),file=stream)
            stream.flush()
            save_file({"x":torch.cat([x for x in vectors if x is not None])},out/f"{offset}.safetensors")
            print(round(time.monotonic()-started,2),offset+len(group),dict(count),flush=True)
    write(out/"ready.json",dict(counts=count,seconds=time.monotonic()-started,
                                  files={p.name:digest(p) for p in sorted(out.iterdir())}))

if __name__=="__main__":
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    prepare(HERE/"cache")
