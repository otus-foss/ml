import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from releases.package_date import openssl, package


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.key, self.model, self.output = root / "key", root / "model", root / "out"
        openssl("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", self.key)
        self.model.write_bytes(b"OTDM\x01" + bytes(40))
        self.expires = int(time.time()) + 600

    def test_signed_bytes(self):
        public = package(self.model, self.key, self.output, 2, 1, self.expires)
        self.assertEqual(130, len(public))
        pem = self.key.with_suffix(".pub")
        openssl("ec", "-in", self.key, "-pubout", "-out", pem)
        payload = (self.output / "catalog.json").read_bytes()
        args = "dgst", "-sha256", "-verify", pem, "-signature", self.output / "catalog.sig"
        openssl(*args, data=payload)
        with self.assertRaises(subprocess.CalledProcessError):
            openssl(*args, data=payload.rstrip())
        self.assertEqual(2, json.loads(payload)["models"][0]["version"])
        self.assertEqual(self.model.read_bytes(), (self.output / "date-model-2.bin").read_bytes())

    def test_reject_invalid_release(self):
        for version, expires in [(1, self.expires), (2, 1)]:
            with self.assertRaises(ValueError):
                package(self.model, self.key, self.output, version, 1, expires)
        self.model.write_bytes(bytes(80))
        with self.assertRaises(ValueError):
            package(self.model, self.key, self.output, 2, 1, self.expires)
        self.assertFalse(self.output.exists())
