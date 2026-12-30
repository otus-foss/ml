# Mail highlighting experiments

The baseline compares four and twelve pretrained E5 layers on the same
synthetic messages. The [contextual model](contextual/METHOD.md) adapts two
of the four layers to distinguish open requests from completed or withdrawn
ones within a message. Both choose exact ranges in the original text.
These experiments do not use conversation history.

The [two-head experiment](pruning/README.md) uses a shared frozen encoder, then checks each proposed phrase against earlier and later messages before applying the display budget.

The [compact experiment](compact/README.md) trains three small classifiers on Mail’s own phrase candidates and compares their displayed choices with v1.

## Inputs

Use a clean copy on Linux with Python 3.12, CPU PyTorch and more than 26 GiB
free. From this directory, activate a virtual environment and install the
[pinned packages](transformer/requirements.txt). The CPU wheel needs the PyTorch
index. Keep Python assertions enabled.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r transformer/requirements.txt
```

Build the [synthetic splits](../../datasets/highlighting/README.md) and set
`OTUS_DATA_PIN` to the verified manifest SHA-256 printed by that build.

Place the original compact student vocabulary at `transformer/tokenizer.model`.
It is a separate 402,094-byte SentencePiece file with SHA-256
`d31c80a5db49f64726bded8bd4156b3f276ab4e9828edf91c9a3b3fe7082c725`.
The full E5 vocabulary cannot replace it. The repository excludes both files
and all weights. The copy in `transformer/vendor` preserves the original date
encoder and tokenization code for this experiment.

## Reproduce the comparison

Run the blocks in order in one Bash session. The acquisition script downloads
three pinned files from intfloat/multilingual-e5-small. For offline use, pass
the directory containing those files as its first argument.

```bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OTUS_DATA_PIN="${OTUS_DATA_PIN:?Set the verified dataset digest first}"
python transformer/acquire.py
mkdir -p training/tmp contextual/tmp
cd training
python core.py
python -m unittest -v test_tools
python -u experiment.py --pin "$OTUS_DATA_PIN" --out run1 --fit 12288 --cal 768 --dev 1536 --pieces 1100000
python paired_results.py run1
export OTUS_BASELINE_PIN=$(sha256sum run1/FROZEN.json | cut -d ' ' -f1)
```

The contextual tests need the compact head from the preceding run. The
[original plan](contextual/PLAN.md) records historical hashes. The new run
pins its own inputs because source paths and provenance have changed.

```bash
cd ../contextual
python -m unittest -v test_context
python prepare_fit.py
export OTUS_SAMPLE_PIN=$(sha256sum cache/sample.json | cut -d ' ' -f1)
python learn_context.py
python evaluate.py freeze
python evaluate.py dev
python evaluate.py verify
```

Keep the three digests with the run. The scripts create local assets, caches
and output directories. Use a fresh copy for another run. Development scores
do not qualify these models for release.
