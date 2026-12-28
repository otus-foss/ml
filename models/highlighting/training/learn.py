"""Fit a fresh contextual classifier over either frozen E5 depth."""

import math
import random
import time
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from core import Classifier, SEED
from samples import targets

BATCH = 64


def train(data,vectors,steps):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    pairs = [(d.features(vectors),targets(d)) for d in data if d.spans]
    if not pairs:
        raise ValueError("No usable proposals")
    head = Classifier()
    all_features = torch.cat([x for x,y in pairs])
    head.center.copy_(all_features.mean(0))
    head.spread.copy_(all_features.std(0,unbiased=False).clamp_min(.001))
    del all_features
    optimizer = torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0015,total_steps=steps,
                                                   pct_start=.12,cycle_momentum=False)
    losses = []
    weights = torch.tensor([1.,1.,1.8,1.8,1.25])
    batches = []
    start = time.perf_counter()
    for step in range(steps):
        if not batches:
            rng.shuffle(pairs)
            batches=[pairs[i:i+BATCH] for i in range(0,len(pairs),BATCH)]
            batches.reverse()
        x,y = zip(*batches.pop())
        lengths = [len(v) for v in x]
        features = pad_sequence(x,batch_first=True)
        labels = pad_sequence(y,batch_first=True,padding_value=-2)
        identify,status = head(features,lengths)
        valid = labels!=-2
        truth = labels[valid]
        present = truth>=0
        proposal = F.binary_cross_entropy_with_logits(identify[valid],present.float(),
                                                      pos_weight=torch.tensor(2.))
        status_loss = F.cross_entropy(status[valid],truth.clamp_min(0),weight=weights,reduction="none")
        mass = torch.where(present,1.,.12)
        loss = .5*proposal+(status_loss*mass).sum()/mass.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
        optimizer.step()
        schedule.step()
        if step%100==0 or step==steps-1:
            losses.append([step+1,float(loss.detach())])
    return head.eval(),dict(steps=steps,batch=BATCH,loss=losses,usable_rows=len(pairs),
                            seconds=time.perf_counter()-start,
                            trainable=sum(p.numel() for p in head.parameters()))


def steps_for(count):
    return max(300, min(1400,math.ceil(6*count/BATCH)))
