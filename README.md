![Otus ML](.github/banner.png)

Otus ML trains and tests models that run on your phone. [Otus Mail](https://github.com/otus-foss/mail)
uses the optional [date model](models/date-detection/README.md) to tell a payment deadline from
an event, a renewal or the end of a trial.

## Experiments

- [Highlighting](models/highlighting/README.md) picks out requests and deadlines that still apply.
- [Corrections](models/relations/README.md) identifies which details a later reply changes.
- [Grouping](models/grouping/README.md) checks whether a newer email replaces an earlier one.

## Contributing

See [synthetic email datasets](datasets/highlighting/README.md) and [model releases](releases/README.md).
Keep private mail, held-out test sets, model weights and signing keys out of Git.

## License

GPL-3.0-or-later, with an [additional permission](LICENSE-EXCEPTION.md) that allows app-store
distribution while the source stays public. See [LICENSE](LICENSE).
