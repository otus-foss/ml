"""Cache synthetic phrases only. A single encoder supplies both heads."""

import json
import sys
import time
from pathlib import Path

from safetensors.torch import save_file

from pipeline import Encoder, torch


def embed(assets, output):
    encoder = Encoder(assets, 4)
    names = json.loads((output / "names.json").read_text())
    start = time.monotonic()
    chunks = []
    for i in range(0, len(names), 4096):
        part = names[i : i + 4096]
        vectors = encoder.encode(part, [4])[4]
        chunks.append(torch.stack([vectors[s] for s in part]))
        print(i + len(part), len(names), round(time.monotonic() - start, 2), flush=True)
    save_file({"vectors": torch.cat(chunks)}, output / "vectors.safetensors")


if __name__ == "__main__":
    embed(Path(sys.argv[1]), Path(sys.argv[2]))
