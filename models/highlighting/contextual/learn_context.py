"""Train a matched pair at the same step, without introducing new examples."""

import random
import json
import time
import math
from collections import defaultdict,Counter
from itertools import combinations
from network import initial, batch_inputs, pack, F
from shared import *

BATCH=24
EPOCHS=10


def read_fit(cache,rows):
    ready=read(cache/"ready.json")
    for f,h in ready["files"].items():
        check(cache/f,h)
    for f,h in read(cache/"sample.json")["pins"].items():
        check(HERE/f,h)
    examples=[json.loads(s) for s in (cache/"fit.jsonl").read_bytes().splitlines()]
    assert len(set(e["i"] for e in examples))==len(examples)
    group={}
    for e in examples:
        start=e["i"]//512*512
        group.setdefault(start,[]).append(e)
    for start,items in group.items():
        x=load_file(cache/f"{start}.safetensors")["x"]
        for e,v in zip(items,x.split([e["n"] for e in items]),strict=True):
            e["x"]=v
            row=rows[e["i"]]
            matches={}
            for idx,(a,b),label in zip(e["index"],e["spans"],e["target"],strict=True):
                if label not in (1,2,3):
                    continue
                for c in row["candidates"]:
                    if a<=c["start"]<c["end"]<=b and STATES[label]==c["status"]:
                        matches[c["text"]]=(idx,label)
            e["matches"]=matches
            e["family"]=(row["family_id"],row["language"])
    return examples


def paired_blocks(examples):
    # Prefer fixed ordered requests with reversed statuses, then individual reversals.
    pool=defaultdict(lambda:[[],[]])
    used=set()
    blocks=[]
    for e in examples:
        for (a,(i,y)),(b,(j,z)) in combinations(e["matches"].items(),2):
            if (y==1)!=(z==1):
                pool[e["family"],a,b][int(y!=1)].append((e,i,j))
    for left,right in pool.values():
        for (a,i,j),(b,k,l) in zip(left,right):
            if a["i"] in used or b["i"] in used:
                continue
            blocks.append(([a,b],[(0,i,1,k),(1,l,0,j)]))
            used.update((a["i"],b["i"]))
    double=len(blocks)
    pool.clear()
    for e in examples:
        if e["i"] not in used:
            for name,(i,y) in e["matches"].items():
                pool[e["family"],name][int(y!=1)].append((e,i))
    for left,right in pool.values():
        for (a,i),(b,j) in zip(left,right):
            if a["i"] in used or b["i"] in used:
                continue
            blocks.append(([a,b],[(0,i,1,j)]))
            used.update((a["i"],b["i"]))
    single=len(blocks)-double
    blocks.extend(([e],[]) for e in examples if e["i"] not in used)
    assert sorted(e["i"] for g,_ in blocks for e in g)==sorted(e["i"] for e in examples)
    return blocks,dict(two_reversed=double,one_reversed=single,unpaired=len(examples)-len(used))


def batches(blocks,rng):
    order=blocks.copy()
    rng.shuffle(order)
    order.sort(key=lambda block:max(e["n"] for e in block[0])//16)
    out=[]
    rows,links=[],[]
    for group,pairs in order:
        if len(rows)+len(group)>BATCH:
            out.append((rows,links))
            rows,links=[],[]
        links.extend((a+len(rows),i,b+len(rows),j) for a,i,b,j in pairs)
        rows.extend(group)
    out.append((rows,links))
    rng.shuffle(out)
    return out


def objective(net,batch,links):
    x,mask,selectable=batch_inputs([e["x"] for e in batch],[e["index"] for e in batch])
    identity,status=net(x,mask,selectable)
    gold=torch.full_like(selectable,-2,dtype=torch.long)
    gold[selectable]=torch.tensor([t for e in batch for t in e["target"]])
    target=gold[selectable]
    marked=target>=0
    one=F.binary_cross_entropy_with_logits(identity[selectable],marked.float(),pos_weight=torch.tensor(2.))
    per=F.cross_entropy(status[selectable],target.clamp_min(0),reduction="none",
                        weight=torch.tensor([1.,1.,1.3,1.3,1.]))
    weights=torch.where(marked,1.,.08)
    two=(per*weights).sum()/weights.sum()
    logits=status[:,:,1]-torch.logsumexp(status[:,:,[0,2,3,4]],-1)
    # Contrast a current request with each obsolete one in the same body.
    active=gold==1
    stale=(gold==2)|(gold==3)
    ids,i,j=torch.where(active[:,:,None]&stale[:,None,:])
    gap=logits[ids,i]-logits[ids,j]
    local=F.softplus(.7-gap).sum()/max(1,len(gap))
    if links:
        a,i,b,j=torch.tensor(links).T
        gap=logits[a,i]-logits[b,j]
        pair=F.softplus(1.-gap).mean()
        correct=int((gap.detach()>0).sum())
    else:
        pair=0.
        correct=0
    return .55*one+two+.22*local+.22*pair,correct


def train(out):
    started=time.monotonic()
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    assert __debug__
    rows=splits()["fit"]
    examples=read_fit(HERE/"cache",rows)
    blocks,pairs=paired_blocks(examples)
    net=initial()
    pretrained=list(net.layers.parameters())
    head=[p for k,p in net.named_parameters() if not k.startswith("layers.")]
    optimizer=torch.optim.AdamW([dict(params=pretrained,lr=.00006),dict(params=head,lr=.0008)],weight_decay=.015)
    schedule=[batches(blocks,rng) for _ in range(EPOCHS)]
    steps=sum(map(len,schedule))
    lr=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda k:min((k+1)/(.06*steps),.12+.88*(steps-k)/(.94*steps)))
    out.mkdir()
    write(out/"training.json",dict(seed=SEED,threads=6,batch=BATCH,epochs=EPOCHS,steps=steps,
          trainable=sum(p.numel() for p in net.parameters()),pretrained_trainable=sum(p.numel() for p in pretrained),
          fit=len(examples),pairs=pairs,cache=digest(HERE/"cache/ready.json"),
          code={p.name:digest(p) for p in (HERE/f for f in ["learn_context.py","network.py","shared.py","windows.py"])}))
    print("steps",steps,"matched",pairs,flush=True)
    initial_weights=[layer.attention.query.weight.detach().clone() for layer in net.layers]
    for epoch,groups in enumerate(schedule,1):
        total=correct=count=0
        then=time.monotonic()
        for step,(batch,links) in enumerate(groups,1):
            optimizer.zero_grad(set_to_none=True)
            loss,hits=objective(net,batch,links)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            lr.step()
            total+=float(loss.detach())
            correct+=hits
            count+=len(links)
            if step==10 or step%100==0:
                print(epoch,step,round(time.monotonic()-then,2),round(total/step,4),correct,count,flush=True)
        delta=[float((layer.attention.query.weight.detach()-start).norm()) for layer,start in zip(net.layers,initial_weights)]
        assert min(delta)>0
        file=out/f"epoch{epoch:02}.safetensors"
        save_file(net.state_dict(),file)
        info=dict(epoch=epoch,sha256=digest(file),loss=total/len(groups),pair_correct=correct,pair_count=count,
                  delta=delta,seconds=time.monotonic()-then,elapsed=time.monotonic()-started)
        with (out/"epochs.jsonl").open("a") as f:
            print(json.dumps(info),file=f)
        print(info,flush=True)
    pack(net,out/"encoder.safetensors")


if __name__=="__main__":
    train(HERE/"run")
