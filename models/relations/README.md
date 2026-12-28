# Corrections between email messages

The prediction unit is a pair of clauses in chronological order. One email can change
a departure and leave a gate, a booking or an action intact. A score for the whole
email cannot tell the reader which words to mark.

Each synthetic pair supplies an old and a new clause, language, scenario family,
relation and exact evidence strings. A replacement changes a value. A confirmation
keeps it. Cancellation withdraws a plan, completion closes a request, and reopening
makes it active again. Unrelated pairs lack evidence for a transition. The model
sees only the clauses. The caller still needs to establish identity, chronology,
the exact text ranges and whether the evidence applies to this specific fact.

Mail currently verifies a direct reference in the same account and conversation,
requires a matching sender with a verified domain, then checks both values in a
complete correction. It never uses this classifier to cross out text, suppress a
request or collapse a conversation. Any future model needs separate tests for
source attribution, wrong-entity matches, reversals and missed changes.
A relation prediction alone cannot authorize a change in the reader.

## Reproduce the experiment

From the ML root with Python 3.12, use a fresh output directory. All data is synthetic.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r models/relations/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B models/relations/train.py out/relations
.venv/bin/python -B models/relations/evaluate.py out/relations
```

Training holds out each of 12 families in turn, keeping translations and variations
together. Character n-grams represent the wording. Typed tokens distinguish a shared
time from a different identifier. The logistic regression export contains the
vocabulary, IDF, weights, intercept and label order. Training checks exported
probabilities against the fitted pipeline on all 3,620 pairs.

On 28 December the 193,765-byte export scored 63.48% across withheld families.
On 200 separately authored examples, 98 predictions were correct. No normalized
clause pairs overlapped. Of 24 real replacements, the top prediction found six
and incorrectly marked five unrelated pairs. Requiring a score of 0.99 accepted
none. Precision at that threshold is undefined. These numbers measure the
classifier on synthetic clauses. They do not measure the reader rules.

The challenge is now a regression fixture. Use a newly authored, unseen set for
the next independent test. Never commit private evaluation data or model weights.
