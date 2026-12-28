"""Local fixtures exercise the boundary between text, training targets and selection."""

import tempfile
from unittest import TestCase,main
from unittest.mock import patch
from types import SimpleNamespace
from contextlib import redirect_stdout
from io import StringIO

from core import *
from samples import load_splits, balanced, docs, record, targets
from assess import calibrate, report, predictions
from experiment import extract,fit,evaluate,verify
from paired_results import reversals
from vendor.utf16 import verify_utf16_span


def sample(kind="active"):
    action = "Please send the receipt only if the package arrived."
    text = "📬 Shipping notes. " + action + " " + "The records are in the cabinet beside the west window. "*18
    start = text.index(action)
    span = dict(start=start,end=start+len(action),text=action)
    return dict(text=text,id="synthetic",language="en",family_id="fixture",split="train",
                spans=[span] if kind=="active" else [],candidates=[dict(span,status=kind)])


class Checks(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tok = tokenizer_at(HERE/"assets/tokenizer.model")

    def test_no_metadata(self):
        current = sample()
        different = dict(sample("withdrawn"),id="another",family_id="other",language="de")
        self.assertEqual(record(current),{"text":current["text"]})
        self.assertEqual(record(current),record(different))
        a,b = docs([current,different],self.tok)
        self.assertEqual(a.spans,b.spans)
        self.assertEqual(a.text,b.text)
        self.assertNotEqual(targets(a).tolist(),targets(b).tolist())

    def test_verified_roles(self):
        with tempfile.TemporaryDirectory(dir=HERE/"tmp") as directory, patch("samples.QUALITY",Path(directory)):
            folder = Path(directory)
            parts = {}
            for role in ("fit","cal","dev"):
                path = folder/(role+".jsonl")
                rows = [dict(sample(),id=role+lang,language=lang,family_id=role)
                        for lang in ("en","de","fr","it")]
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
                parts[role] = dict(sha256=digest(path),rows=len(rows))
            pin = folder/"manifest.json"
            write(pin,dict(splits=parts))
            self.assertEqual(len(load_splits(digest(pin))["fit"]),4)
            with self.assertRaises(ValueError):
                load_splits("0"*64)
            path.write_text(path.read_text().replace('"family_id": "dev"', '"family_id": "fit"'))
            with self.assertRaises(AssertionError):
                load_splits(digest(pin))
            parts["dev"]["sha256"] = digest(path)
            pin.write_text(json.dumps(dict(splits=parts)))
            with self.assertRaises(AssertionError):
                load_splits(digest(pin))

    def test_balance(self):
        data = [dict(id=i,family_id=str(i//4),language=l)
                for i in range(18) for l in ("it","fr","de","en")]
        ordered = balanced(data)
        self.assertEqual(ordered,balanced(data))
        self.assertEqual(len({r["family_id"] for r in ordered[:20]}),5)
        self.assertEqual(len(ordered),72)

    def test_selection_and_scoring(self):
        rows = [sample(s) for s in ("active","irrelevant","completed","withdrawn","ambiguous")]
        examples = docs(rows,self.tok)
        results = []
        for doc in examples:
            confidence = [.99 if t.startswith("Please") else .01 for t in doc.text]
            probs = [[0.,1.,0.,0.,0.]]*len(doc.text)
            ranked = ranks(doc.body,doc.spans,confidence,probs)
            result = (ranked,confidence,probs)
            results.append(result)
            spans = select(doc.body,ranked,.5,.08)
            self.assertEqual(len(spans),1)
            self.assertEqual(verify_utf16_span(doc.body.text,*spans[0]),rows[0]["spans"][0]["text"])
        cal = calibrate(examples,results)
        self.assertFalse(cal["choice"]["qualified"])
        with tempfile.TemporaryDirectory(dir=HERE/"tmp") as directory:
            primary,gates=report(Path(directory),examples,results,.5,False)
        self.assertEqual(primary["stale"],2)
        self.assertEqual(primary["supported"],1)
        self.assertEqual(primary["ambiguous"],1)
        self.assertFalse(gates["safe"])
        ok = calibrate([examples[0]]*20,[results[0]]*20)
        self.assertTrue(ok["choice"]["qualified"])

    def test_freeze_sequence(self):
        # Exercise sample pinning and reporting without training on test fixtures.
        splits = {role:[dict(sample(),id=role+str(i),family_id=role) for i in range(8)]
                  for role in ("fit","cal","dev")}
        options = SimpleNamespace(fit=8,cal=8,dev=8,pieces=30000,pin="test")
        mock_model = Classifier().eval()
        with torch.no_grad():
            for param in mock_model.parameters():
                param.zero_()
            mock_model.identify.bias.fill_(9.)
            mock_model.status[-1].bias[1]=9.
        with tempfile.TemporaryDirectory(dir=HERE/"tmp") as directory, redirect_stdout(StringIO()):
            out = Path(directory)
            with patch("experiment.train",return_value=(mock_model,dict(seconds=0,loss=[0]))):
                fit(out,splits,options)
            self.assertFalse((out/"results.json").exists())
            verify(out)
            evaluate(out,splits)
            self.assertEqual(len(read(out/"results.json")),3)
            runtime = Predictor(out/"compact")
            actual = runtime.predict(record(sample()))
            self.assertTrue(actual["spans"])
            self.assertTrue(all(a<b for a,b in actual["spans"]))
            self.assertFalse(runtime.predict(dict(text="No changes."))["spans"])
            (out/"compact/choice.json").write_text("{}")
            with self.assertRaises(AssertionError):
                verify(out)

    def test_swap(self):
        rows,outputs = [],[]
        for i in range(2):
            row = sample()
            row["candidates"].append(dict(text="Shipping notes.",start=2,end=17,status="completed"))
            row["candidates"].sort(key=lambda x:x["start"])
            for j,c in enumerate(row["candidates"]):
                c["status"]="active" if i==j else "completed"
            rows.append(row)
            c = row["candidates"][i]
            outputs.append(dict(units=200,spans=[[c["start"]+1,c["end"]+1]]))
        self.assertEqual(reversals(rows,outputs)["correct_both"],1)

    def test_runtime_cache(self):
        torch.manual_seed(SEED)
        encoder=Encoder(HERE/"assets",12)
        rows=[sample(),dict(sample(),text="📚 Please resend the tracking number. The order closed.")]
        data=docs(rows,self.tok)
        features,_=extract(encoder,data,"fixture")
        with tempfile.TemporaryDirectory(dir=HERE/"tmp") as directory:
            for d in DEPTHS:
                arm=Path(directory)/str(d)
                arm.mkdir()
                head=Classifier().eval()
                save_file(head.state_dict(),arm/"head.safetensors")
                write(arm/"choice.json",dict(depth=d,threshold=.5))
                runner=Predictor(arm)
                for doc,res in zip(data,predictions(data,head,features[d]),strict=True):
                    actual=runner.predict(record(doc.row),0,.08)
                    expected=select(doc.body,res[0],.5,.08) if doc.body else []
                    self.assertEqual(actual["spans"],expected)
                self.assertEqual(runner.predict(dict(text="📎"*9000))["reason"],"limit")
                self.assertEqual(runner.predict(dict(text="No update."))["spans"],[])
                self.assertEqual(runner.predict(dict(text="No update."),None)["reason"],"off")


if __name__=="__main__":
    main()
