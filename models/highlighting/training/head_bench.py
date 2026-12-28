"""Exercise optimizer throughput using random tensors and synthetic labels only."""

from types import SimpleNamespace
from core import *
from samples import Document
from learn import train
import time

torch.set_num_threads(2)
torch.manual_seed(1)
templates=["The request is closed.","Was the package received?","Please wait.","Here are the notes."]
vec = {t:torch.randn(384) for t in templates}
data = []
for n in range(256):
    texts=(templates*5)[:10+n%11]
    spans=[(i*30,i*30+len(t)) for i,t in enumerate(texts)]
    labels=[dict(start=a,end=b,status=STATES[(i+n)%5]) for i,(a,b) in enumerate(spans) if (i+n)%4==0]
    data.append(Document(dict(candidates=labels),None,spans,texts,"ok"))
head,report=train(data,vec,60)
report["steps_per_second"]=report["steps"]/report["seconds"]
print(report,flush=True)
write(HERE/"head-throughput.json",report)
