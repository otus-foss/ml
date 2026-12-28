"""Encode all visible text, including nonselectable updates, in source order."""

import regex
from shared import *
from vendor.segmentation import detect_text_links
from vendor.utf16 import merge_intervals
from torch.nn.utils.rnn import pad_sequence
from dataclasses import dataclass

BINS=4
LIMIT=4096
CONTEXT=128


@dataclass
class Input:
    document:Document
    ids:list
    bounds:list
    index:list


def phrases(body,spans):
    text=body.text
    protected=merge_intervals(body.protected+detect_text_links(text))
    for a,b in spans:
        marker=regex.match(r"(?:[•●▪*\-]|[0-9]{1,2}[.)])\s+",text[a:b])
        start=a+marker.end() if marker else a
        end=b
        if text[b-1] in ".!?" and text[b-2]!=".":
            end=b-1
            while end>start and text[end-1].isspace():
                end-=1
        if any(l<start<r or l<end<r for l,r in protected) or count_units(text[start:end])<2:
            start,end=a,b
        yield start,end


def segments(body,spans):
    # A one-word cancellation or a heading may change the meaning of a later request.
    for l,r in body.blocks:
        cursor=l
        for a,b in spans:
            if l<=a<b<=r:
                if body.text[cursor:a].strip():
                    yield cursor,a,False
                yield a,b,True
                cursor=b
        if body.text[cursor:r].strip():
            yield cursor,r,False


def encode_record(item,tok,minimum=0,density=.10):
    body,spans,stop=propose(item,minimum,density)
    def empty(reason):
        return Input(Document(None,body,[],[],reason),[],[],[])
    if stop:
        return empty(stop["reason"])
    bounds,ids,indices=[],[],[]
    for a,b,marked in segments(body,spans):
        pieces=tok.encode(body.text[a:b])
        if not pieces:
            if marked:
                return empty("invalid")
            continue
        if marked:
            indices.append(len(bounds))
        bounds.append((len(ids),len(ids)+len(pieces)))
        ids.extend(p+2 if p>=3 else 2 for p in pieces)
    if len(ids)>LIMIT or len(bounds)>CONTEXT:
        return empty("limit")
    chosen=list(phrases(body,spans))
    assert len(chosen)==len(indices)
    document=Document(None,body,chosen,[body.text[a:b] for a,b in chosen],"ok")
    return Input(document,ids,bounds,indices)


def training_input(row,tok):
    example=encode_record(record(row),tok)
    example.document.row=row
    return example


def chunks(ids):
    for start in range(0,len(ids),446):
        part=ids[start:start+510]
        yield start,[0,*part,1]
        if start+510>=len(ids):
            break


def compress(sequence,bounds):
    # Four ordered means per segment preserve early and late cues within each phrase.
    edges=[(a+i*(b-a)//BINS,a+((i+1)*(b-a)+BINS-1)//BINS)
           for a,b in bounds for i in range(BINS)]
    left,right=torch.tensor(edges).T
    sums=nn.functional.pad(sequence.cumsum(0),(0,0,1,0))
    return (sums[right]-sums[left])/(right-left).unsqueeze(-1)


@torch.inference_mode()
def features(net,examples,batch=10):
    windows=[(i,start,torch.tensor(tok)) for i,ex in enumerate(examples) for start,tok in chunks(ex.ids)]
    windows.sort(key=lambda w:len(w[2]))
    partial={}
    result=[None]*len(examples)
    for off in range(0,len(windows),batch):
        section=windows[off:off+batch]
        tokens=pad_sequence([w[2] for w in section],batch_first=True,padding_value=-1)
        mask=tokens>=0
        x=net.norm(net.words(tokens.clamp_min(0))+net.positions.weight[:tokens.shape[1]])
        for layer in net.layers[:2]:
            x=layer(x,mask[:,None,None,:])
        for (i,start,ids),piece in zip(section,x,strict=True):
            item=examples[i]
            y=piece[1:len(ids)-1]
            if len(item.ids)>510:
                chunks_i=partial.setdefault(i,[])
                chunks_i.append((start,y.clone()))
                if len(chunks_i)<1+(len(item.ids)-510+445)//446:
                    continue
                y=torch.cat([v if s==0 else v[64:] for s,v in sorted(partial.pop(i))])
            assert len(y)==len(item.ids)
            result[i]=compress(y,item.bounds)
    assert not partial
    return result
