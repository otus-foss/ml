# Mail grouping research

The v3 model estimates whether one automated message replaces another. For example,
a delivery notice can replace a packing update. A receipt or an unfinished request
can still matter after delivery.

This is a research baseline. The synthetic splits reuse some templates under
different family IDs, including across challenge validation and test sets. Their
scores cannot establish performance on new senders. Keep this candidate out of
automatic inbox grouping pending independent validation.

## Reproduce the data

Run these commands from this directory on Linux with Python 3.12. The smoke test
uses only the standard library. It rebuilds six synthetic files in a temporary
directory and checks their bytes against the original training manifest.

```sh
python3.12 -B -m unittest -v test_grouping
```

The generators cover English, German, French and Italian. They create 10,216
training pairs plus development pairs and message sequences. They need no
mailbox, external dataset or model download.

## Train and verify

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONHASHSEED=0
python -B train.py
python -B verify_and_manifest.py
```

Training replaces local outputs in `data/`, `experiments/` and `frozen/`.
The verifier retrains in a temporary directory, checks array and decision parity,
tests late delivery and swapped inputs, then writes `manifest.json`. Git ignores
these outputs. The verifier checks exact pair overlap and family IDs. It cannot
detect paraphrases or reused templates.

## Try a pair

After training, call `candidate.predict(a, b)` with two dictionaries containing
`subject`, `preview` and `received`. The caller must restrict pairs to the same
account, automated sender and recipient. The model ignores arrival order when
choosing which update replaces the other.

The result is `a_replaces_b`, `b_replaces_a`, `keep_both` or `unrelated`.
Inference uses NumPy and `frozen/supersession_dir_v3_int8.npz`. Pass a local
`pathlib.Path` as `bundle_path` to try another compatible bundle.
