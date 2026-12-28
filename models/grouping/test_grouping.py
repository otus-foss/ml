"""Check the synthetic v3 data without training or installing dependencies."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import data_gen


# Digests from the original v3 training manifest, before the migration.
EXPECTED = {
    "train.jsonl": "053dd0e58d3e6ab8685df0e873b5b155beaa6e2c5a2ba7124652efe0ea53b89f",
    "val_fam.jsonl": "cd2360d2bfbbd6b6c3d417ae7d203e2ac9f67d4731c19eef7ea2c543bf155d37",
    "test_fam.jsonl": "e5b211a8487aec1fe1cbec820d469174584677066168fb4a0af9e5f3505c4176",
    "challenge_val.jsonl": "dcc18cd0629bc7e901a5212073883a87ae4392cf46d7046a810fc243d40062a2",
    "challenge_test.jsonl": "200d5dfea7490fcc2efe70efc1146bbffcb1497cce600c8a42d53698983c0d55",
    "seq_test.jsonl": "efdc6e5db83092b9e26550d37e7aac7d28cc56f6c517702a38ee8422055800db",
}


class GroupingDataTest(unittest.TestCase):
    def test_synthetic_splits_match_original_training_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            data_gen.generate_all_datasets(output)
            self.assertEqual({path.name for path in output.iterdir()}, set(EXPECTED))
            for name, digest in EXPECTED.items():
                with self.subTest(split=name):
                    self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
