# Synthetic mail for highlighting

Run this in a fresh copy of the ML repository on Linux with Python 3.12 and Bash.
Generation needs the shared text utilities in `models/highlighting/transformer/vendor`.
It runs offline once you have installed `regex`.

```sh
python -m pip install regex==2026.12.31
./build.sh
```

Each of the ten generators builds 5,000 synthetic messages. The script checks
each shard against [its original digest](shards.sha256), runs the validator tests,
then checks each split against the [original split digests](splits.sha256).
It refuses to replace existing data.

The [split policy](quality/POLICY.md) assigns entire generators to one role.
The file determines the role, even when the source record says `train`.

| File under `quality/` | Messages | Families | Use |
| --- | ---: | ---: | --- |
| fit.jsonl | 35,000 | 325 | Train weights |
| cal.jsonl | 5,000 | 25 | Choose a threshold |
| dev.jsonl | 10,000 | 50 | Compare development runs |

Translations and template variations share families. These counts say little
about accuracy on personal mail. No independent test material belongs here.

Save the final manifest digest for [training](../../models/highlighting/README.md).
The manifest records tool versions and paths, so its digest can change even
when every message is identical. Keep the generated files out of Git.
