# Model releases

The only supported release is a date model for runtime 1. Mail still downloads
version 1 from its existing release. Catalog checks stay off until Mail pins
the production public key and the release assets are readable without credentials.
Keep this repository private until the owner explicitly approves a distribution plan.
Never ship a repository token in an app.

## Prepare a release offline

First run the [date comparison](../models/date-detection/README.md) against the
target Mail runtime and check the accuracy criteria in Core decision 0026.
The packager checks the header and size. Only the Kotlin test exercises inference.

Run from the ML root. Set MODEL to the tested export, KEY to an external P-256
private key, PREVIOUS to the highest published version and OUTPUT to a new
directory outside the checkout. Pick an expiry in Unix seconds.

```sh
python3 releases/package_date.py "$MODEL" "$KEY" "$OUTPUT" \
  --previous "$PREVIOUS" --version "$((PREVIOUS + 1))" --expires "$EXPIRES"
```

Compare the printed public point with Mail's pin through a trusted channel.
The command uploads nothing. The detached DER signature covers the exact
catalog bytes, including the final newline, using ECDSA with SHA-256.

## Distribution contract

Mail reads `catalog.json` and `catalog.sig` from the latest GitHub release
of otus-foss/ml. For version N, the tag is `date-model-N` and the weight file is
`date-model-N.bin`. Include the base model license. Verify that the versioned
asset is available before marking that release latest. Never replace a published
file. To restore known good weights, package them with a higher version.

An expired catalog cannot install new weights. Renew it before expiry using a
higher version. Key rotation and changes to the runtime format require an app
release. The current packager writes a single entry. Extend it to retain all
active entries before adding a second model.
