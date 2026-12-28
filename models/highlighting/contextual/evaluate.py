"""Calibrate, pin every decision, then compare the two immutable drivers."""

from shared import *
from runtime import Runtime,encode_record
from assess import calibrate,report,predictions
from paired_results import paired,difference,reversals
from samples import docs
from core import load_head
from experiment import verify as verify_prior
import time
import os
import json
import shutil
import platform

OUT=HERE/"run"
START=time.monotonic()


def log(*args):
    print(round(time.monotonic()-START,2),*args,flush=True)


def pins():
    names=["shared.py","windows.py","prepare_fit.py","learn_context.py","network.py","runtime.py",
           "bridge.py","evaluate.py","PLAN.md","cache/sample.json","cache/ready.json",
           "run/training.json","run/epochs.jsonl","run/encoder.safetensors",
           "run/tokenizer.model","run/cal.json","run/choice.json","run/epoch10.safetensors"]
    files=[HERE/n for n in names]+[PREVIOUS/n for n in
           ("FROZEN.json","compact/dev.json","compact/outputs.jsonl","results.json")]
    return {os.path.relpath(f,HERE):digest(f) for f in files}


def verified():
    check(PREVIOUS/"FROZEN.json",os.environ["OTUS_BASELINE_PIN"])
    verify_prior(PREVIOUS)
    check(HERE/"PLAN.md","88c75c043428c663fdd7ec6df3e0147527c236615bca626bccf13d359f64b596")
    check(HERE/"cache/sample.json",os.environ["OTUS_SAMPLE_PIN"])
    training=read(OUT/"training.json")
    for f,h in training["code"].items():
        check(HERE/f,h)
    check(HERE/"cache/ready.json",training["cache"])
    epochs=[json.loads(s) for s in (OUT/"epochs.jsonl").read_bytes().splitlines()]
    assert [m["epoch"] for m in epochs]==list(range(1,11))
    for m in epochs:
        check(OUT/("epoch%02d.safetensors"%m["epoch"]),m["sha256"])
    if (OUT/"FROZEN.json").exists():
        assert read(OUT/"FROZEN.json")["files"]==pins()


def score(rows,model):
    documents=[]
    ranked=[]
    for i in range(0,len(rows),256):
        group=rows[i:i+256]
        examples=[encode_record(record(row),model.tok) for row in group]
        ranked.extend(model.score(examples))
        for example,row in zip(examples,group,strict=True):
            doc=example.document
            doc.row=row
            documents.append(doc)
        log("scored",len(documents))
    return documents,ranked


def freeze():
    verified()
    assert not (OUT/"FROZEN.json").exists()
    rows=splits()["cal"]
    shutil.copyfile(ASSETS/"tokenizer.model",OUT/"tokenizer.model")
    model=Runtime(OUT,calibrating=True)
    documents,results=score(rows,model)
    calibration=calibrate(documents,results)
    choice=calibration["choice"]
    write(OUT/"cal.json",calibration)
    write(OUT/"choice.json",dict(threshold=choice["cut"],matched_calibration=choice["qualified"]))
    package=["encoder.safetensors","tokenizer.model","choice.json"]
    write(OUT/"FROZEN.json",dict(files=pins(),manifest=PIN,seed=SEED,settings=[150,.08],
          package={name:(OUT/name).stat().st_size for name in package},
          parameters=sum(p.numel() for net in (model.prefix,model.top) for p in net.parameters()),
          python=platform.python_version(),torch=torch.__version__))
    log("calibration",choice)
    log("frozen",digest(OUT/"FROZEN.json"))
    verified()


def prior_scores(rows):
    encoder=Encoder(ASSETS,4)
    data=docs(rows,encoder.tok)
    unique=sorted({s for d in data for s in d.text})
    vectors={}
    for i in range(0,len(unique),6000):
        vectors.update(encoder.encode(unique[i:i+6000],[4])[4])
    head=load_head(PREVIOUS/"compact/head.safetensors")
    return data,predictions(data,head,vectors)


def saved(folder):
    return [json.loads(s) for s in (folder/"outputs.jsonl").read_bytes().splitlines()]


def matched(rows,baseline,current):
    left,right=[read(f/"dev.json") for f in (baseline,current)]
    a,b=saved(baseline),saved(current)
    assert all(x["id"]==y["id"]==r["id"] and x.get("units")==y.get("units") for x,y,r in zip(a,b,rows,strict=True))
    return dict(bootstrap=paired(left,right),changes=difference(a,b,rows),old_swaps=reversals(rows,a),
                new_swaps=reversals(rows,b),precision_matched=all(d["gates"]["precision"] and
                d["gates"]["calibration"] for d in (left,right)))


def dev():
    assert (OUT/"FROZEN.json").exists()
    verified()
    rows=splits()["dev"]
    model=Runtime(OUT)
    choice=read(OUT/"choice.json")
    data,results=score(rows,model)
    primary,gates=report(OUT,data,results,model.cut,choice["matched_calibration"])
    log("primary",primary,gates)
    paired_cut=matched(rows,PREVIOUS/"compact",OUT)
    log("frozen comparison",paired_cut)
    current=OUT/"contextual050"
    current.mkdir()
    report(current,data,results,.50,False)
    baseline=OUT/"prior050"
    baseline.mkdir()
    data,results=prior_scores(rows)
    old=read(PREVIOUS/"compact/dev.json")
    cut=old["threshold"]
    for doc,(ordered,_,_),output in zip(data,results,saved(PREVIOUS/"compact"),strict=True):
        chosen=select(doc.body,ordered,cut,.08) if doc.body and doc.body.units>=150 else []
        assert chosen==output["spans"]
    prior,_=report(baseline,data,results,.50,False)
    assert prior==old["scores"]["common_0.50"]
    assert read(current/"dev.json")["scores"]["150/8"]==read(OUT/"dev.json")["scores"]["common_0.50"]
    common=matched(rows,baseline,current)
    write(OUT/"comparison.json",dict(frozen=paired_cut,common=common))
    log("common comparison",common)
    verified()


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    {"freeze":freeze,"dev":dev,"verify":verified}[sys.argv[1]]()
