import json
import unittest

import numpy as np

from encode import encode
from evaluate import measure, report
from labels import labels, matches
from train import quantize


class CompactTest(unittest.TestCase):
    def test_utf16(self):
        self.assertEqual(labels({"text": "📬 Call.", "gold": ["Call."], "stale": []}), [[(3, 8)], []])

    def test_input_has_no_annotations(self):
        row = {"text": "Hi", "later": ["Yes"], "gold": ["Hi"], "family": "fit"}
        self.assertEqual(encode(row), "SGk=\tWWVz")

    def test_stale_wins_over_live(self):
        hits, counts = measure("0:12", [(0, 6)], [(6, 12)])
        self.assertFalse(hits)
        self.assertEqual(counts["obsolete"], 1)

    def test_partial_match_is_bounded_and_unique(self):
        self.assertFalse(matches((0, 3), (0, 12)))
        hits, counts = measure("0:6,6:12", [(0, 12)], [])
        self.assertEqual(len(hits), 1)
        self.assertEqual(counts["unsupported"], 1)
        self.assertEqual(counts["exact"], 0)

    def test_quantization(self):
        self.assertEqual(quantize(np.array([-2., 0., 2.])).tobytes(), bytes([129, 0, 127]))

    def test_paired_counts_include_abstentions(self):
        row = json.dumps({"text": "Go. Sit.", "gold": ["Go.", "Sit."], "stale": []})
        counts = report([row, row], ["2\t12\t\t\t0:3\t\t\t4:8\n", "0\n"])["amounts"]["More"]
        self.assertEqual((counts["live"], counts["lost"], counts["gained"]), (4, 1, 1))
        with self.assertRaises(ValueError):
            report([row], [])
