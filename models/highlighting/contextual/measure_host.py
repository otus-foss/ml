"""Time isolated CPU runtimes with the same 25 records as the scale timing probe."""

import sys
import json
import subprocess
import random
import statistics
import time
import math
from pathlib import Path


def peak():
    return int(next(s for s in Path("/proc/self/status").read_text().splitlines()
                    if s.startswith("VmHWM:")).split()[1])


def run_one(name):
    import bridge
    from core import Predictor,torch
    from shared import PREVIOUS
    torch.set_num_threads(1)
    inputs=json.load(sys.stdin)
    baseline=peak()
    start=time.perf_counter()
    engine=bridge.engine() if name=="contextual" else Predictor(PREVIOUS/"compact")
    load_ms=1000*(time.perf_counter()-start)
    predict=bridge.predict if name=="contextual" else engine.predict
    answers,ms=[],[]
    for item in inputs:
        started=time.perf_counter()
        result=predict(item)
        ms.append(1000*(time.perf_counter()-started))
        answers.append(result["spans"])
    print(json.dumps(dict(before_kib=baseline,peak_kib=peak(),load_ms=load_ms,first_ms=ms[0],
                          median_ms=statistics.median(ms[1:]),p95_ms=sorted(ms[1:])[math.ceil(.95*(len(ms)-1))-1],
                          over150=sum(x>150 for x in ms),spans=answers,ms=ms)))


def compare():
    from evaluate import OUT,PREVIOUS,saved,verified,write,splits,record,SEED
    verified()
    rows=splits()["dev"]
    outputs={"prior":saved(PREVIOUS/"compact"),"contextual":saved(OUT)}
    ids=[i for i,r in enumerate(outputs["prior"]) if r.get("units",0)>=150]
    random.Random(SEED).shuffle(ids)
    ids=ids[:25]
    batch=json.dumps([record(rows[i]) for i in ids])
    result={}
    for name,values in outputs.items():
        raw=subprocess.check_output([sys.executable,__file__,name],text=True,input=batch)
        data=json.loads(raw)
        data["mismatches"]=sum(x!=values[i]["spans"] for i,x in zip(ids,data.pop("spans"),strict=True))
        print(name,{k:v for k,v in data.items() if k!="ms"},flush=True)
        result[name]=data
    write(OUT/"host.json",dict(threads=1,ids=[rows[i]["id"] for i in ids],results=result))


if __name__=="__main__":
    if len(sys.argv)>1:
        run_one(sys.argv[1])
    else:
        compare()
