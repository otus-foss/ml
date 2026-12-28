import unittest

import torch

from corpus import DATA
from ordered import Timeline, authored, features
from pipeline import batch, context, evidence


class Chronology(unittest.TestCase):
    def test_roles_and_order(self):
        row = {
            "history": ["Please go ahead."],
            "later": [
                {"text": "Leave it here.", "speaker": "other"},
                {"text": "Take it home.", "speaker": "sender"},
            ],
        }
        turns = context(row, True)
        pairs = evidence(["First line", "Take it home", "More notes"], 1, turns, True)
        self.assertEqual(
            [s for s, _ in pairs],
            [
                "Please go ahead",
                "First line",
                "More notes",
                "Leave it here",
                "Take it home",
            ],
        )
        self.assertEqual(pairs[-2][1][6:], [0, 0, 1, 0])
        self.assertEqual(pairs[-1][1][6:], [1, 0, 0, 1])
        self.assertIsNone(
            context({"later": [{"text": "Hello there.", "speaker": "invalid"}]}, True)
        )

    def test_masked_padding(self):
        model = Timeline().eval()
        v = torch.randn(3, 384)
        for pairs in ([], [(1, [1.0] * 10)]):
            row = (0, pairs)
            solo = model.prune(*batch([row], v, 10))
            mixed = model.prune(*batch([row, (1, [(2, [0.0] * 10)] * 3)], v, 10))
            torch.testing.assert_close(solo[0], mixed[0])

    def test_training_pairs(self):
        for source, size in (("life", 80), ("work", 80), ("reversals", 16)):
            rows = list(authored(DATA / f"{source}.tsv"))
            self.assertEqual(len(rows), 2 * size)
            self.assertEqual(len({r["text"] for r in rows}), size)
            features(rows)
