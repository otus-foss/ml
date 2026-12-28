import unittest

from pipeline import Candidate, Heads, batch, context, evidence, select, split, torch

PASSPORT = (
    "Thanks for getting back to us. We've reviewed your application and everything looks good. "
    "Please upload your passport by Friday. Once we've received it, we'll continue processing your request."
)


class Selection(unittest.TestCase):
    def test_passport(self):
        body, spans = split({"text": PASSPORT})
        self.assertEqual(body.units, 29)
        a, b = next((a, b) for a, b in spans if PASSPORT[a:b].startswith("Please"))
        self.assertEqual(PASSPORT[a:b], "Please upload your passport by Friday")
        for amount in (0.05, 0.08, 0.10):
            self.assertEqual(select(body, [Candidate(a, b, 6, 0.99)], amount), [[a, b]])
        self.assertIsNone(split({"text": PASSPORT}, 150)[0])

    def test_independent_clauses(self):
        raw = "Send the plan; bring the tickets."
        _, spans = split({"text": raw})
        self.assertEqual(
            [raw[a:b] for a, b in spans], ["Send the plan", "bring the tickets"]
        )
        self.assertEqual(split({"text": raw, "excluded": [[0, 13]]})[1], [])

    def test_nested_and_utf16(self):
        body, _ = split({"text": "📬 " + "word " * 100})
        proposals = [Candidate(i, i + 19, 4, 1 - i / 100) for i in (2, 22, 42)]
        self.assertEqual(select(body, proposals, 0.05), [[3, 22]])
        self.assertEqual(select(body, proposals, 0.08), [[3, 22], [23, 42]])
        self.assertEqual(select(body, [], 0.10), [])

    def test_context_bounds(self):
        self.assertEqual(len(context({"history": ["Cancel this."] * 5})), 5)
        self.assertIsNone(context({"history": ["Cancel this."] * 6}))
        self.assertIsNone(context({"later": ["Cancel this."] * 5}))
        self.assertIsNone(context({"history": [""]}))
        self.assertEqual(evidence(["Get the keys"], 0, []), [])
        model = Heads()
        out = model.prune(*batch([(0, [])], torch.zeros(1, 384)))
        self.assertTrue(torch.isfinite(out).all())


class RuntimeBehavior(unittest.TestCase):
    def test_recheck_reuses_embeddings_and_prunes_before_selecting(self):
        from collections import OrderedDict
        from unittest.mock import Mock

        from pipeline import Reader

        reader = Reader.__new__(Reader)
        reader.cache = OrderedDict()
        reader.encoder = Mock()
        reader.encoder.encode.side_effect = lambda names, depths: {
            4: {s: torch.ones(384) for s in names}
        }
        reader.heads = Mock()
        reader.heads.detector.return_value = torch.tensor([[9.0], [8.0]])
        reader.heads.prune.side_effect = [
            torch.tensor(
                [[10.0, 0.0, 0.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
            ),
            torch.tensor(
                [[0.0, 10.0, 0.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
            ),
        ]
        row = {"text": "Upload the passport. Send the lease."}
        self.assertEqual(reader.predict(row, 0), [[0, 19]])
        row["later"] = ["The passport arrived."]
        self.assertEqual(reader.predict(row, 0), [[21, 35]])
        self.assertEqual(
            reader.encoder.encode.call_args.args[0], ["The passport arrived"]
        )

    def test_ambiguous_proposal_never_gets_minimum_budget(self):
        from collections import OrderedDict
        from unittest.mock import Mock

        from pipeline import Reader

        reader = Reader.__new__(Reader)
        reader.cache = OrderedDict()
        reader.encoder = Mock()
        reader.encoder.encode.return_value = {4: {"Send the lease": torch.ones(384)}}
        reader.heads = Mock()
        reader.heads.detector.return_value = torch.tensor([[8.0]])
        reader.heads.prune.return_value = torch.zeros(1, 6)
        self.assertEqual(reader.predict({"text": "Send the lease."}, 0), [])
