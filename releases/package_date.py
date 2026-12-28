"""Prepare a signed date release locally. This command never uploads files."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

P256 = bytes.fromhex("3059301306072a8648ce3d020106082a8648ce3d030107034200")
MAX_BYTES = 32 * 1024 * 1024


def openssl(*args, data=None):
    return subprocess.run(["openssl", *args], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout


def package(model: Path, key: Path, output: Path, version: int, previous: int, expires: int):
    if not 1 <= previous < version <= 2**31 - 1 or not time.time() < expires < 2**63:
        raise ValueError("Choose a newer version and a future expiry in Unix seconds")
    if not 36 < model.stat().st_size <= MAX_BYTES:
        raise ValueError("Invalid date model size")
    weights = model.read_bytes()
    if not weights.startswith(b"OTDM\x01\x00\x00\x00"):
        raise ValueError("Expected date runtime format 1")
    public = openssl("ec", "-in", key, "-pubout", "-conv_form", "uncompressed", "-outform", "DER")
    if not public.startswith(P256) or len(public) != len(P256) + 65:
        raise ValueError("Use a P-256 signing key")
    entry = dict(id="date-model", version=version, runtimeVersion=1, minimumAppVersion=1,
                 bytes=len(weights), sha256=hashlib.sha256(weights).hexdigest())
    catalog = dict(schema=1, expires=expires, models=[entry])
    payload = (json.dumps(catalog, sort_keys=True, separators=(",", ":")) + "\n").encode()
    signature = openssl("dgst", "-sha256", "-sign", key, data=payload)
    output.mkdir(parents=True, exist_ok=False)
    (output / f"date-model-{version}.bin").write_bytes(weights)
    (output / "catalog.json").write_bytes(payload)
    (output / "catalog.sig").write_bytes(signature)
    return public[len(P256):].hex()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "key", "output"):
        parser.add_argument(name, type=Path)
    for name in ("version", "previous", "expires"):
        parser.add_argument("--" + name, type=int, required=True)
    print(package(**vars(parser.parse_args())))
