"""Fit and freeze both capacity arms before opening the development scoring path."""

import argparse
import gc
import os
import platform
import shutil
import time
from core import (HERE, PREVIOUS, DEPTHS, SEED, Encoder, read, write, digest, load_head,
                  torch, save_file, Path)
from learn import train, steps_for
from assess import predictions, calibrate, report
from samples import load_splits, describe, docs

ARMS = {"compact":4,"medium":12,"compact_small":4}
ASSETS = HERE/"assets"
START = time.monotonic()


def note(*args):
    print(round(time.monotonic()-START,1),"s",*args,flush=True)


def files():
    prior = [PREVIOUS/name for name in ("predict_model.py","encoding.py","measure.py","acquire.py",
             "requirements.txt","vendor/units.py","vendor/utf16.py","vendor/cleaning.py",
             "vendor/segmentation.py","vendor/network.py","vendor/pieces.py","vendor/import_shards.py")]
    current = [HERE/name for name in ("core.py","samples.py","assess.py","learn.py","experiment.py",
                                     "PLAN.md","benchmark.py","head_bench.py","paired_results.py","test_tools.py")]
    return {os.path.relpath(p,HERE):digest(p) for p in current+prior+sorted(ASSETS.iterdir())}


def pick_fit(rows,tokenizer,budget):
    chosen = []
    unique = set()
    pieces = 0
    for offset in range(0,len(rows),512):
        block = docs(rows[offset:offset+512],tokenizer)
        fresh = {t for doc in block for t in doc.text} - unique
        required = sum(len(tokenizer.encode("query: "+s))+2 for s in fresh)
        if chosen and pieces+required>budget:
            break
        unique.update(fresh)
        pieces+=required
        chosen.extend(block)
        if len(chosen)%4096==0:
            note("sample",len(chosen),"fit rows",pieces,"pieces")
    return chosen,pieces


def extract(encoder,data,role):
    strings = [t for doc in data for t in doc.text]
    start = time.perf_counter()
    unique = sorted(set(strings))
    vectors = {d:{} for d in DEPTHS}
    for i in range(0,len(unique),6000):
        outputs = encoder.encode(unique[i:i+6000],DEPTHS)
        for d,vec in outputs.items():
            vectors[d].update(vec)
        note(role,min(i+6000,len(unique)),"of",len(unique),"unique sentences")
    return vectors,dict(sentences=len(strings),unique=len(unique),elapsed=time.perf_counter()-start)


def freeze(out,plan):
    assert files()==plan["dependencies"]
    paths = [out/"plan.json"]
    for arm in ARMS:
        paths += [out/arm/name for name in ("head.safetensors","choice.json","fit.json","cal.json")]
    pins = {str(p.relative_to(out)):digest(p) for p in paths}
    write(out/"FROZEN.json",dict(sha256=pins,dependencies=plan["dependencies"],
          manifest=plan["manifest"],minimum=150,density=.08,seed=SEED,arms=ARMS))
    note("freeze",digest(out/"FROZEN.json"))


def verify(out):
    frozen = read(out/"FROZEN.json")
    assert files()==frozen["dependencies"]
    for path,pin in frozen["sha256"].items():
        assert digest(out/path)==pin,path
    return frozen


def fit(out,splits,args):
    encoder = Encoder(ASSETS,12)
    data,pieces = pick_fit(splits["fit"][:args.fit],encoder.tok,args.pieces)
    n = len(data)
    small = max(4,(n//16)*4)
    assert n>small and n%4==0
    steps = steps_for(n)
    plan = dict(manifest=args.pin,seed=SEED,steps=steps,preflight_pieces=pieces,
                requested=dict(fit=args.fit,cal=args.cal,dev=args.dev,pieces=args.pieces),
                dependencies=files(),python=platform.python_version(),torch=torch.__version__,
                fit=describe(splits["fit"][:n]), compact_small=describe(splits["fit"][:small]),
                cal=describe(splits["cal"][:args.cal]),dev=describe(splits["dev"][:args.dev]))
    write(out/"plan.json",plan)
    note("pinned",n,small,plan["cal"]["n"],plan["dev"]["n"],"rows,",pieces,"unique fit pieces")
    train_vectors,performance = extract(encoder,data,"fit")
    write(out/"fit-encoding.json",performance)
    for arm,depth in ARMS.items():
        folder = out/arm
        folder.mkdir()
        subset = data[:small] if arm=="compact_small" else data
        head,info = train(subset,train_vectors[depth],steps)
        save_file(head.state_dict(),folder/"head.safetensors")
        write(folder/"fit.json",info)
        note(arm,"trained",info["seconds"],"seconds",info["loss"][-1])
    del train_vectors,data,subset,head
    gc.collect()
    calibration = docs(splits["cal"][:args.cal],encoder.tok)
    vectors,performance = extract(encoder,calibration,"cal")
    write(out/"cal-encoding.json",performance)
    for arm,depth in ARMS.items():
        folder = out/arm
        head = load_head(folder/"head.safetensors")
        result = calibrate(calibration,predictions(calibration,head,vectors[depth]))
        write(folder/"cal.json",result)
        write(folder/"choice.json",dict(depth=depth,threshold=result["choice"]["cut"],
              matched_calibration=result["choice"]["qualified"]))
        note(arm,"calibration",result["choice"])
    freeze(out,plan)


def evaluate(out,splits):
    verify(out)
    plan = read(out/"plan.json")
    rows = splits["dev"][:plan["dev"]["n"]]
    assert describe(rows)==plan["dev"]
    encoder = Encoder(ASSETS,12)
    data = docs(rows,encoder.tok)
    vectors,performance = extract(encoder,data,"dev")
    write(out/"dev-encoding.json",performance)
    results = {}
    for arm,depth in ARMS.items():
        folder = out/arm
        config = read(folder/"choice.json")
        head = load_head(folder/"head.safetensors")
        scores = predictions(data,head,vectors[depth])
        primary,gates = report(folder,data,scores,config["threshold"],config["matched_calibration"])
        size = sum(p.stat().st_size for p in (ASSETS/"tokenizer.model",ASSETS/f"encoder{depth}.safetensors",
                   ASSETS/"assets.json",folder/"head.safetensors",folder/"choice.json"))
        params = read(ASSETS/"assets.json")["backbone"][str(depth)]["parameters"]
        results[arm] = dict(primary=primary,gates=gates,bytes=size,threshold=config["threshold"],
                            parameters=params+sum(p.numel() for p in head.parameters()))
        note(arm,results[arm])
    write(out/"results.json",results)
    verify(out)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pin",required=True)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--fit",type=int,default=32768)
    parser.add_argument("--cal",type=int,default=768)
    parser.add_argument("--dev",type=int,default=1536)
    parser.add_argument("--pieces",type=int,default=1600000)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert all(k>0 and k%4==0 for k in (args.fit,args.cal,args.dev))
    out=args.out.resolve()
    assert out.is_relative_to(HERE) and shutil.disk_usage(HERE).free>26*1024**3
    splits=load_splits(args.pin)
    out.mkdir()
    fit(out,splits,args)
    gc.collect()
    evaluate(out,splits)


if __name__=="__main__":
    main()
