"""Check all cross-generator pairs that could reach the overlap threshold."""
from collections import Counter, defaultdict
from itertools import groupby


def near_pairs(rows):
    # With Jaccard >= 3/4 each row can miss at most a quarter of its own grams.
    # Both rarity-ordered prefixes must therefore contain the first common gram.
    vocabulary = {}
    grams = []
    frequency = Counter()
    for row in rows:
        words = row.words
        group = set()
        for i in range(len(words)-3):
            gram = words[i:i+4]
            group.add(vocabulary.setdefault(gram, len(vocabulary)))
        grams.append(group)
        frequency.update(group)
    del vocabulary
    posted = defaultdict(list)
    for _, batch in groupby(range(len(rows)), key=lambda i: rows[i].key):
        pending = []
        for i in batch:
            group = grams[i]
            if not group:
                continue
            prefix = sorted(group, key=lambda g: (frequency[g], g))[:len(group)//4 + 1]
            possible = {j for g in prefix for j in posted.get(g, ())}
            for j in sorted(possible):
                other = grams[j]
                if 4*min(len(group), len(other)) < 3*max(len(group), len(other)):
                    continue
                shared = len(group & other)
                union = len(group) + len(other) - shared
                if 4*shared >= 3*union:
                    yield rows[j], rows[i], round(shared/union, 5)
            pending.append((i, prefix))
        for i, prefix in pending:
            for g in prefix:
                posted[g].append(i)


def deduplicate(rows, rejected):
    stats = Counter()
    rows.sort(key=lambda r: (r.key, r.line))

    def remaining():
        return [r for r in rows if r.location not in rejected]

    def groups(key):
        for _, batch in groupby(sorted(remaining(), key=key), key=key):
            group = list(batch)
            if len(group) > 1:
                yield group

    def reject(group, reason):
        stats[reason + "_groups"] += 1
        for r in group:
            rejected[r.location] = reason

    for group in groups(lambda r: r.data["id"]):
        reject(group, "duplicate_id")
    for group in groups(lambda r: r.body):
        annotations = {(r.language, tuple((c["start"], c["end"], c["status"]) for c in r.candidates))
                       for r in group}
        if len(annotations) > 1:
            reject(group, "conflicting_annotations")
        elif len({r.key for r in group}) > 1:
            reject(group, "cross_source_body")
        else:
            reject(group[1:], "equivalent_copy")
    for attr in ("words", "context"):
        for group in groups(lambda r: getattr(r, attr)):
            if attr == "context" and len(group[0].context) < 20:
                continue
            if len({r.key for r in group}) > 1:
                reject(group, "cross_source_" + attr)
    examples = []
    for left, right, score in near_pairs(remaining()):
        stats["near_pairs"] += 1
        if len(examples) < 20:
            examples.append([left.location, right.location, score])
        rejected[left.location] = rejected[right.location] = "cross_source_near"
    return remaining(), {"counts": stats, "near_examples": examples}
