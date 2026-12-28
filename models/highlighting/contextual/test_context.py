"""Synthetic invariants. None of these messages enter optimization or calibration."""

import tempfile
import unittest
import shutil
from unittest.mock import patch
import bridge
from runtime import Runtime, clean, encode_record, DENSITIES
from shared import *
from windows import features, chunks
from network import initial, pack
from learn_context import objective, paired_blocks
from vendor.utf16 import verify_utf16_span
from evaluate import score, prior_scores, report, matched, saved
from diagnosis import compare_rows


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(SEED)
        cls.folder=tempfile.TemporaryDirectory(dir=HERE/"tmp")
        cls.addClassCleanup(cls.folder.cleanup)
        directory=Path(cls.folder.name)
        cls.model=initial()
        pack(cls.model,directory/"encoder.safetensors")
        shutil.copyfile(ASSETS/"tokenizer.model",directory/"tokenizer.model")
        write(directory/"choice.json",dict(threshold=.5))
        cls.engine=Runtime(directory)
        cls.tok=cls.engine.tok

    def test_pairing(self):
        batch=[dict(i=i,family=("a","en"),matches=matches) for i,matches in enumerate([
            {"x":(0,1),"y":(1,3)},{"x":(0,2),"y":(1,1)},{"z":(4,1)},{"z":(5,3)},{}])]
        blocks,count=paired_blocks(batch)
        self.assertEqual(count,dict(two_reversed=1,one_reversed=1,unpaired=1))
        self.assertEqual(blocks[0][1],[(0,0,1,0),(1,1,0,1)])

    def test_trainable_language_layers(self):
        batch=[dict(x=torch.randn(12,384),index=[0,2],target=[1,2]),
               dict(x=torch.randn(16,384),index=[1,2],target=[3,1])]
        loss,_=objective(self.model,batch,[(0,0,1,1),(1,2,0,2)])
        loss.backward()
        for layer in self.model.layers:
            self.assertGreater(layer.attention.query.weight.grad.norm().item(),0)

    def test_context_and_offsets(self):
        action="Only send the invoice if the payment has not arrived"
        text="📬 Here are the notes.\n• "+action+".\n"+"Our records list the original order number. "*5+"\nCancelled."
        item=encode_record(dict(text=text),self.tok)
        doc=item.document
        self.assertIn(action,doc.text)
        span=doc.spans[doc.text.index(action)]
        self.assertEqual(verify_utf16_span(text,*doc.body.offsets.cp_range_to_u16(*span)),action)
        self.assertGreater(len(item.bounds),len(doc.spans))

    def test_long_tail(self):
        text="A delivery for the northern office is still with the driver. "*53
        samples=[encode_record(dict(text=text+tail),self.tok) for tail in
                 ("Please wait until Friday.","The driver finished on Monday.")]
        self.assertTrue(all(len(s.ids)>510 for s in samples))
        for e in samples:
            restored=[]
            for start,ids in chunks(e.ids):
                restored.extend(ids[1 if not start else 65:-1])
            self.assertEqual(restored,e.ids)
        a,b=features(self.engine.prefix,samples)
        self.assertFalse(torch.allclose(a[-4:],b[-4:]))
        self.assertEqual(len(a),4*len(samples[0].bounds))
        self.assertTrue(all(len(d[0])==len(s.document.spans)
                            for s,d in zip(samples,self.engine.score(samples))))

    def test_metadata_independence(self):
        text="The document is in your folder. "*10
        x=dict(text=text)
        y=dict(text=text,candidates=[dict(start=0,end=7,status="withdrawn")],language="it",
               family_id="anything",history=["different"],spans=[[0,7]],id="any")
        self.assertEqual(clean(x),clean(y))
        self.assertEqual(self.engine.predict(x,0),self.engine.predict(y,0))
        self.assertEqual(self.engine.predict(None)["reason"],"invalid")
        self.assertEqual(self.engine.predict(dict(text="📬"*9000))["reason"],"limit")
        self.assertEqual(self.engine.predict(dict(text="Short."))["reason"],"short")

    def test_runtime(self):
        model=self.engine
        rows=[dict(text="Please check the file. "+"The record includes the name of the courier. "*22)]
        docs,output=score(rows,model)
        doc=docs[0]
        with patch.object(bridge,"engine",return_value=model):
            for density in DENSITIES:
                expected=select(doc.body,output[0][0],model.cut,density)
                self.assertEqual(bridge.predict(rows[0],150,density)["spans"],expected)
        with patch.object(bridge,"engine",side_effect=AssertionError):
            self.assertEqual(bridge.predict(rows[0],None)["reason"],"off")

    def test_paired_scoring(self):
        action="Please check the file"
        text=action+". "+"The record includes the name of the courier. "*22
        span=dict(start=0,end=len(action),text=action)
        rows=[dict(id=str(i),language="en",family_id="example",text=text,spans=[span] if i else [],
                   candidates=[dict(span,status="active" if i else "completed")]) for i in (0,1)]
        with tempfile.TemporaryDirectory(dir=HERE/"tmp") as target:
            left,right=Path(target)/"left",Path(target)/"right"
            left.mkdir()
            right.mkdir()
            report(left,*prior_scores(rows),.50,False)
            report(right,*score(rows,self.engine),.50,False)
            self.assertFalse(matched(rows,left,right)["precision_matched"])
            audit=compare_rows(rows,saved(left),saved(right))
            self.assertEqual(audit["counts"]["total"]["messages"],2)

    def test_positive_and_negative(self):
        text="Please send the corrected receipt. "+"The old records are in the file. "*26
        ex=encode_record(dict(text=text),self.tok)
        n=len(ex.document.spans)
        prob=[[0.,1.,0.,0.,0.]]*n
        table=ranks(ex.document.body,ex.document.spans,[1.]+[0.]*(n-1),prob)
        with patch.object(self.engine,"score",return_value=[(table,[],[])]):
            for d in DENSITIES:
                chosen=self.engine.predict(dict(text=text),150,d)["spans"]
                self.assertEqual([verify_utf16_span(text,*p) for p in chosen],["Please send the corrected receipt"])
        with patch.object(self.engine,"score",return_value=[([],[],[])]):
            self.assertEqual(self.engine.predict(dict(text=text))["spans"],[])


if __name__=="__main__":
    unittest.main()
