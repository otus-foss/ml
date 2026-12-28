"""Fetch only three pinned data files. Accept a local date-model directory first."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent / "base"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FILES = {
    "config.json": "60a2a84020f1d74cc53ea9e8c4e91cf4af6c2b68",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
}


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def check(path, expected):
    if len(expected) == 40:
        blob = b"blob %d\0" % path.stat().st_size + path.read_bytes()
        actual = hashlib.sha1(blob).hexdigest()
    else:
        actual = digest(path)
    if expected != actual:
        raise ValueError(f"Unexpected file hash for {path}")


if __name__ == "__main__":
    BASE.mkdir(exist_ok=True)
    local = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    for name, expected in FILES.items():
        path = BASE / name
        if not path.exists():
            assert shutil.disk_usage(BASE).free > 26 * 1024**3
            tmp = path.with_suffix(".partial")
            if local:
                shutil.copyfile(local / name, tmp)
            else:
                url = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REVISION}/{name}"
                subprocess.run(
                    ["curl", "-q", "--proto", "=https", "--retry", "3", "-fsSL", "-o", tmp, url],
                    check=True,
                )
            check(tmp, expected)
            tmp.replace(path)
        check(path, expected)
        print(name, digest(path), flush=True)
