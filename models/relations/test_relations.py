import unittest

from train import checked, features, logistics, request_examples


class RelationTest(unittest.TestCase):
    def test_unique_pairs_and_evidence(self):
        rows = checked([*logistics.rows(), *request_examples.rows()])
        self.assertEqual(len(rows), 3620)
        self.assertEqual(len({r["family"] for r in rows}), 12)
        with self.assertRaises(ValueError):
            checked([rows[0], rows[0]])

    def test_no_gold_inputs(self):
        row = next(iter(logistics.rows()))
        self.assertEqual(features(row), features({"old": row["old"], "new": row["new"]}))

    def test_shared_reference_is_distinct_from_shared_time(self):
        old = "Flight BM42 at 18:20"
        moved = features(dict(old=old, new="Flight BM42 at 19:20"))
        other = features(dict(old=old, new="Flight BM43 at 18:20"))
        self.assertIn("refsame", moved)
        self.assertIn("timeother", moved)
        self.assertIn("refother", other)
        self.assertIn("timesame", other)
