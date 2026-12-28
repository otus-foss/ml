"""Shared pretrained prefix, sentence proposals and the local inference path."""

from pathlib import Path
import json
import sys
import torch
from torch import nn
from safetensors.torch import load_file,save_file

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "transformer"
sys.path.insert(1,str(PREVIOUS))
from acquire import BASE, FILES, check, digest, REVISION
from encoding import tokenizer_at
from predict_model import Candidate, preflight, sentences, select, DENSITIES, LENGTHS, response
from vendor.network import Model, from_base
from vendor.units import count_units

DEPTHS = (4,12)
STATES = ("irrelevant","active","completed","withdrawn","ambiguous")
SEED = 1729


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def materialize(folder):
    import shutil
    torch.manual_seed(SEED)
    for name, expected in FILES.items():
        check(BASE/name, expected)
    tokenizer = PREVIOUS/"tokenizer.model"
    check(tokenizer,"d31c80a5db49f64726bded8bd4156b3f276ab4e9828edf91c9a3b3fe7082c725")
    sub = tokenizer_at(tokenizer)
    full = tokenizer_at(BASE/"sentencepiece.bpe.model")
    ids = [full.piece_to_id(sub.id_to_piece(i))+1 for i in range(3,sub.vocab_size())]
    assert min(ids)>=4 and len(ids)==len(set(ids))
    model = from_base(str(BASE),list(range(12)),ids)
    model.classify = nn.Identity()
    folder.mkdir()
    shutil.copyfile(tokenizer, folder/"tokenizer.model")
    assets = dict(source="intfloat/multilingual-e5-small", revision=REVISION,
                  tokenizer=digest(tokenizer), dims=model.dims, backbone={})
    state = {}
    for key,tensor in model.state_dict().items():
        if tensor.ndim==2:
            scale = tensor.abs().amax(1,keepdim=True).clamp_min(1e-12)/127
            state[key+".scale"] = scale
            state[key] = (tensor/scale).round().clamp(-127,127).to(torch.int8)
        else:
            state[key] = tensor
    for d in DEPTHS:
        path = folder/f"encoder{d}.safetensors"
        part = {k:v for k,v in state.items() if not k.startswith("layers.") or int(k.split(".")[1])<d}
        save_file(part,path)
        assets['backbone'][str(d)] = dict(bytes=path.stat().st_size,sha256=digest(path),
            parameters=sum(x.numel() for k,x in part.items() if not k.endswith(".scale")))
    write(folder/"assets.json",assets)
    print(json.dumps(assets), flush=True)


class Encoder:
    def __init__(self,folder,depth):
        config = read(folder/"assets.json")
        file = folder/f"encoder{depth}.safetensors"
        check(file,config["backbone"][str(depth)]["sha256"])
        check(folder/"tokenizer.model",config["tokenizer"])
        self.tok = tokenizer_at(folder/"tokenizer.model")
        with torch.device("meta"):
            model = Model(*config["dims"][:-1],depth)
            model.classify = nn.Identity()
        state = load_file(file)
        for k in list(state):
            if k.endswith(".scale"):
                name = k.removesuffix(".scale")
                state[name] = state[name].float()*state.pop(k)
        model.load_state_dict(state,assign=True)
        self.net = model.eval()
        self.depth = depth

    def piece_ids(self,text):
        pieces = self.tok.encode("query: "+text)
        if len(pieces)>510:
            raise OverflowError("sentence exceeds E5 limit")
        return torch.tensor([0,*[p+2 if p>=3 else 2 for p in pieces],1])

    @torch.no_grad()
    def batch(self,items,depths):
        data = nn.utils.rnn.pad_sequence(items,batch_first=True,padding_value=-1)
        mask = data>=0
        net = self.net
        x = net.norm(net.words(data.clamp_min(0))+net.positions.weight[:data.shape[1]])
        outputs = {}
        for d,layer in enumerate(net.layers,1):
            x = layer(x,mask[:,None,None,:])
            if d in depths:
                outputs[d] = (x*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
        return outputs

    def encode(self,texts,depths,batch_size=48):
        items = sorted(((t,self.piece_ids(t)) for t in sorted(set(texts))),key=lambda p:len(p[1]))
        result = {d:{} for d in depths}
        for i in range(0,len(items),batch_size):
            names,ids = zip(*items[i:i+batch_size])
            for d,vec in self.batch(ids,depths).items():
                result[d].update(zip(names,vec.unbind(),strict=True))
        return result


class Classifier(nn.Module):
    """Score whether a sentence is a candidate, then resolve its status in message order."""
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(384))
        self.register_buffer("spread",torch.ones(384))
        self.features = nn.Sequential(nn.Linear(384,128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.2))
        self.identify = nn.Linear(128,1)
        self.context = nn.GRU(128,96,batch_first=True,bidirectional=True)
        self.status = nn.Sequential(nn.Dropout(.2),nn.Linear(320,len(STATES)))

    def forward(self,x,lengths):
        f = self.features(((x-self.center)/self.spread).clamp(-6,6))
        packed = nn.utils.rnn.pack_padded_sequence(f,lengths,batch_first=True,enforce_sorted=False)
        sequence,_ = self.context(packed)
        context,_ = nn.utils.rnn.pad_packed_sequence(sequence,batch_first=True,total_length=x.shape[1])
        return self.identify(f).squeeze(-1), self.status(torch.cat([f,context],-1))


def propose(record,minimum=0,density=.10):
    body,stop = preflight(record,minimum,density)
    if stop:
        return None,[],stop
    spans = list(sentences(body))
    if not spans or len(spans)>128:
        return body,[],response([],"no_candidates" if not spans else "limit",body.units)
    return body,spans,None


def ranks(body,spans,identity,state):
    results = []
    for (a,b),detect,prob in zip(spans,identity,state,strict=True):
        active = prob[1]
        score = detect*active if detect>=.5 and active==max(prob) else -1.
        results.append(Candidate(a,b,count_units(body.text[a:b]),score))
    return results


def classify(head,features):
    lens = [len(v) for v in features]
    x = nn.utils.rnn.pad_sequence(features,batch_first=True)
    identify,states = head(x,lens)
    return [(a[:n].sigmoid().tolist(),b[:n].softmax(-1).tolist())
            for a,b,n in zip(identify,states,lens,strict=True)]


def load_head(path):
    head = Classifier()
    head.load_state_dict(load_file(path))
    return head.eval()


class Predictor:
    def __init__(self,folder):
        config = read(folder/"choice.json")
        self.depth = config["depth"]
        self.threshold = config["threshold"]
        self.encoding = Encoder(HERE/"assets",self.depth)
        self.head = load_head(folder/"head.safetensors")

    @torch.no_grad()
    def predict(self,record,min_words=150,density=.08):
        if density not in DENSITIES:
            density = .08
        body,spans,stop = propose(record,min_words,density)
        if stop:
            return stop
        strings = [body.text[a:b] for a,b in spans]
        try:
            vectors = self.encoding.encode(strings,[self.depth])[self.depth]
        except OverflowError:
            return response([],"limit",body.units)
        features = torch.stack([vectors[s] for s in strings])
        identity,status = classify(self.head,[features])[0]
        candidates = ranks(body,spans,identity,status)
        selected = select(body,candidates,self.threshold,density)
        return response(selected,"selected" if selected else "abstain",body.units)


if __name__=="__main__":
    torch.set_num_threads(2)
    materialize(HERE/"assets")
