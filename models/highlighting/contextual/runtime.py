"""Text-only contextual inference. Annotations stay outside this module."""

from shared import *
from windows import encode_record, features
from network import unpack, batch_inputs
from predict_model import DENSITIES, LENGTHS


def clean(item):
    if not isinstance(item,dict):
        return {}
    return {k:item[k] for k in ("text","excluded","links","emphasis") if k in item}


class Runtime:
    def __init__(self,folder,calibrating=False):
        self.prefix,self.top=unpack(folder/"encoder.safetensors")
        self.tok=tokenizer_at(folder/"tokenizer.model")
        self.cut=None if calibrating else read(folder/"choice.json")["threshold"]

    @torch.inference_mode()
    def score(self,examples):
        vectors=features(self.prefix,examples)
        output=[([],[],[]) for _ in examples]
        usable=[i for i,x in enumerate(vectors) if x is not None]
        for start in range(0,len(usable),24):
            batch=usable[start:start+24]
            inputs=batch_inputs([vectors[i] for i in batch],[examples[i].index for i in batch])
            det,status=self.top(*inputs)
            for i,a,s in zip(batch,det,status,strict=True):
                item=examples[i]
                doc=item.document
                confidence=a[item.index].sigmoid().tolist()
                probabilities=s[item.index].softmax(-1).tolist()
                ordered=ranks(doc.body,doc.spans,confidence,probabilities)
                output[i]=(ordered,confidence,probabilities)
        return output

    def predict(self,item,min_words=150,density=.08):
        if density not in DENSITIES:
            density=.08
        ex=encode_record(clean(item),self.tok,min_words,density)
        doc=ex.document
        if not doc.spans:
            if doc.body is None:
                from predict_model import preflight
                return preflight(clean(item),min_words,density)[1]
            return response([],doc.reason,doc.body.units)
        ordered=self.score([ex])[0][0]
        chosen=select(doc.body,ordered,self.cut,density)
        return response(chosen,"selected" if chosen else "abstain",doc.body.units)
