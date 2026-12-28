#!/usr/bin/env bash
# Run in a clean research copy. Existing datasets are never replaced.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python -c 'if not __debug__: raise SystemExit("Disable Python optimization before validating datasets.")'
for path in data/*/READY data/*/data.jsonl quality/manifest.json; do
    if [[ -e "$path" ]]; then
        echo "Output already exists at $path. Start with a clean copy." >&2
        exit 1
    fi
done
while read -r checksum path; do
    dir=${path%/*}
    options=()
    case "${dir##*/}" in
        ambiguity) options=(--publish);;
        community) options=(--seal);;
        household|orders) options=(--write);;
    esac
    python "$dir/generate.py" "${options[@]}"
    if [[ -f "$dir/validate.py" ]]; then
        python "$dir/validate.py"
    fi
    echo "$checksum  $path" | sha256sum --check
    if [[ ! -f "$dir/READY" ]]; then
        printf '%s\n' "$checksum" > "$dir/READY"
    fi
done < shards.sha256
cd quality
python -m unittest -v
pin=$(python publish.py)
python check.py "$pin"
sha256sum --check ../splits.sha256
printf 'Verified manifest SHA-256 %s\n' "$pin"
