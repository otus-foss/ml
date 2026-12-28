# Otus ML

Train and evaluate local mail models here. The apps build without this checkout.
Keep it next to `core`, `mail` and `calendar` for the Kotlin compatibility tests.

- [Date detection](models/date-detection/README.md) trains and exports the optional model used by Mail.
- [Highlighting](models/highlighting/README.md) selects phrases in the original text. Its [generators](datasets/highlighting/README.md) reproduce 50,000 synthetic messages.
- [Grouping](models/grouping/README.md) estimates whether a newer message replaces an older one.
- [Corrections](models/relations/README.md) tests how a later clause changes an earlier one. Mail uses explicit corrections only.

Highlighting and grouping are experiments. Neither has passed the checks for a phone release.
Keep private mail, held-out evaluations, signing keys and model files outside Git.
The training guides list the required external assets.

## Checks

Run from this directory with Python 3.12 and OpenSSL.

```sh
python3 -m unittest discover -s tests
(cd models/grouping && python3 -B -m unittest test_grouping)
```

See [model releases](releases/README.md) to prepare a signed update without changing the app.
