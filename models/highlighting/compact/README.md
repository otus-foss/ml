# Compact highlighting experiment

Keep Mail v1. The compact reader improved development recall but lost a valid highlight overall on the independent More comparison. It also missed the print shop condition in the poster example. Mail does not load these weights.

## Reproduce the development run

Use Python 3.12, JDK 17 or later and a local build of Mail shared at
`e665debe1f84f76b3bb2b1f90f355e2265a9fea8`. The script uses that build's
Gradle cache for Kotlin 2.4.21 and coroutines 1.11.0. Set MAIL_JAR to the
absolute path of the shared Android runtime classes.jar. Build the
[synthetic splits](../../../datasets/highlighting/README.md) first. Run here
in an activated virtual environment with a new output directory outside Git.

```bash
python -m pip install numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0
./run.sh ../../../datasets/highlighting/quality "$HOME/otus-compact-output"
```

The pinned solver warns about future removal. Changing solvers requires a fresh comparison.
Two fits produced the same 1,446-byte file, SHA-256
`8ce8380132862ffc86fdfb099654de23f311fd3a55858935c4d6899e5d34f871`.
This size excludes Kotlin code and the Mail parser. Median time for proposal,
feature extraction and scoring on the development JVM was 3.16 ms per message.
It excludes body preparation and selection. Phone latency and battery cost are unknown.

## What the reader sees

The driver reads a base64 UTF-8 body followed by tab-separated base64 replies
in chronological order. Supply only authored text from the same conversation.
The caller must check account, participants and thread membership and repeat
inference after replies. The model cannot verify who has authority to cancel a request.

Mail generates candidate ranges and rejects unsafe text. Three linear classifiers
share 480 binary feature slots. The proposer sees only the first 256, including
word hashes, lengths, time and request cues and Mail's original score. The
pruner and pairwise ranker also see nearby sentences, the last reply and the
latest segment sharing a term. Context covers up to eight following sentences
and eight replies of up to 2,048 UTF-16 units each. A shared term can link the
wrong task. No model generates replacement text or proves a correction.

The 35,000 fit messages and 8,192 generated examples yielded 416,621 candidates
and 305,384 ranking pairs. The generator includes 3,584 paired controls and
1,024 single-message corrections. It relies on explicit references and templates.
Fit treats completed and withdrawn candidates as proposals, then trains the
pruner to keep active ones. The ranker learns within-message preferences.
Calibration uses 5,000 separate meeting emails. After an initial F1 fit yielded
too many stale selections on development data, the final cutoff of 78 maximized
calibration F1 while preserving candidate precision and allowing at most 65%
of v1's stale candidate count. This constraint applies before display selection.

## What appeared after selection

Both readers use one plain-text chunk, minimum length zero, Mail's four-phrase
limit and the same 8%, 15% and 25% budgets. Each cell gives valid, obsolete
and unsupported counts in that order. A match covers at least half of both
ranges in UTF-16 units. Obsolete matches take precedence. Each active label
earns credit once. Development labels often omit punctuation, so overlap
counts do not establish exact phrase quality.

| Synthetic set | Amount | v1 | Compact | Active gained / lost |
| --- | --- | --- | --- | --- |
| Development, 10,000 | Less | 1296 / 862 / 738 | 1861 / 830 / 761 | 1202 / 637 |
| | Balanced | 2317 / 1433 / 1176 | 2963 / 1440 / 1331 | 1393 / 747 |
| | More | 2834 / 1736 / 1373 | 3560 / 1772 / 1618 | 1562 / 836 |
| Independent, 108 | Less | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 |
| | Balanced | 5 / 2 / 0 | 8 / 2 / 1 | 5 / 2 |
| | More | 18 / 5 / 0 | 17 / 5 / 1 | 5 / 6 |

Two separate GPT authors supplied 27 independent emails per language across
English, German, French and Italian. The 108 normalized bodies were distinct
and absent from fit, generated, calibration and development data. This check
does not rule out similar phrasing. The authors labeled 97 active and 41
obsolete details. More matched 16 active spans exactly with v1 and 15 with
Compact. Short messages often leave little room for a whole sentence.
The independent set was scored once after freezing code and weights.
Keep it retired. The next comparison needs fresh cases and should isolate
candidate coverage, word budgets and incorrect cancellation decisions.
