![Otus ML](.github/banner.png)

Otus ML trains and tests models that run on your phone. [Otus Mail](https://github.com/otus-foss/mail)
uses the optional [date model](models/date-detection/README.md) to tell a payment deadline from
an event, a renewal or the end of a trial.

> [!NOTE]
> You can build [Otus Mail](https://github.com/otus-foss/mail) and
> [Otus Calendar](https://github.com/otus-foss/calendar) without this repository.
> The release tools currently support only the date model.

## Experiments

What happens when a reply changes part of an earlier email? If a flight moves from 9 to 11
but the gate stays the same, Mail needs to know which details still matter.

- [Highlighting](models/highlighting/README.md) picks phrases to show in the original email.
  The [compact model](models/highlighting/compact/README.md) checks later replies before it
  ranks the phrases that still apply.
- [Corrections](models/relations/README.md) looks for the exact words that change a detail,
  such as the departure time. Mail currently marks only explicit corrections.
- [Grouping](models/grouping/README.md) checks whether a newer message replaces an older one.
  A delivery notice can replace a shipping update while the receipt stays useful.

## Run the checks

With Python 3.12 and OpenSSL installed, you can check the release tools and reproduce the
grouping data without downloading any model weights.

```sh
git clone https://github.com/otus-foss/ml
cd ml
python3 -m unittest discover -s tests
(cd models/grouping && python3 -B -m unittest test_grouping)
```

For Kotlin compatibility tests, keep this checkout alongside [Otus Core](https://github.com/otus-foss/core),
[Otus Mail](https://github.com/otus-foss/mail) and [Otus Calendar](https://github.com/otus-foss/calendar).
Each model guide lists the dependencies and data it needs.

## Contributing

Start with the [synthetic email generators](datasets/highlighting/README.md) to reproduce
50,000 messages in English, German, French and Italian. Keep private mail, held-out test sets,
model weights and signing keys out of Git.

See [model releases](releases/README.md) for how to package and sign a date model separately
from the app.

## License

GPL-3.0-or-later, with an [additional permission](LICENSE-EXCEPTION.md) that allows app-store
distribution while the source stays public. See [LICENSE](LICENSE).
