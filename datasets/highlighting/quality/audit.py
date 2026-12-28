"""Describe the effective diversity of the generated records and their label cues."""
from collections import Counter, defaultdict
from itertools import combinations

from records import LANGS, STATES, normalized, phrase_units, tokens


def coverage(rows):
    result = {}
    for lang in LANGS:
        group = [r for r in rows if r.language == lang]
        eligible = [r for r in group if r.units >= 150]
        gold = [r for r in eligible if r.actionable]
        statuses = Counter(c["status"] for r in eligible for c in r.candidates)
        messages = Counter(s for r in eligible for s in {c["status"] for c in r.candidates})
        result[lang] = dict(rows=len(group), eligible=len(eligible), actionable=len(gold),
                            no_action=len(eligible)-len(gold),
                            messages_by_status={s: messages[s] for s in STATES},
                            candidates_by_status={s: statuses[s] for s in STATES},
                            gold_fits_8=sum(sum(phrase_units(c["text"]) for c in r.data["spans"])
                                            <= r.units*8//100 for r in gold))
    return result


def split(rows):
    by_source = defaultdict(list)
    for row in rows:
        by_source[row.key].append(row)
    dev = [s for s in ("household", "corrections", "travel", "orders", "community", "social", "deadlines")
           if s in by_source][:2]
    if len(dev) < 2:
        raise ValueError("not enough development sources")
    attempts = {}
    for cal in ("meetings", "community", "social", "orders", "travel", "deadlines", "resolved", "household", "corrections"):
        if cal in dev or cal not in by_source:
            continue
        cells = coverage(by_source[cal])
        attempts[cal] = cells
        if all(cell["actionable"] and cell["no_action"] for cell in cells.values()):
            break
    else:
        raise ValueError("no calibration generator meets policy")
    roles = {"fit": [r for r in rows if r.key not in dev and r.key != cal],
             "cal": by_source[cal], "dev": [r for r in rows if r.key in dev]}
    if not all(roles.values()):
        raise ValueError("empty role")
    return roles, attempts


def swaps(rows):
    # Require the very same two phrases in the same order. Other wording can vary.
    pairs = defaultdict(Counter)
    for row in rows:
        if row.units < 150:
            continue
        for left, right in combinations(row.candidates, 2):
            states = {left["status"], right["status"]}
            if states not in ({"active", "completed"}, {"active", "withdrawn"}):
                continue
            key = (row.family, row.language, normalized(left["text"]), normalized(right["text"]),
                   next(iter(states-{"active"})))
            if key[2] != key[3]:
                pairs[key][left["status"] == "active"] += 1
    return {s: sum(len(values) == 2 and key[-1] == s for key, values in pairs.items())
            for s in ("completed", "withdrawn")}


def describe(rows):
    families = Counter(r.family for r in rows)
    phrases = {normalized(c["text"]) for r in rows for c in r.candidates}
    contexts = Counter(r.context for r in rows)
    return dict(rows=len(rows), sources=sorted({r.key for r in rows}), families=len(families),
                max_rows_per_family=max(families.values(), default=0), unique_bodies=len({r.body for r in rows}),
                digit_masked_bodies=len({r.words for r in rows}), distinct_phrases=len(phrases),
                contexts_without_candidates=len(contexts), most_repeated_context=next(iter(contexts.most_common(1)), (None,0))[1],
                rows_with_masks=sum(bool(r.data.get("excluded")) for r in rows),
                actionable=sum(r.actionable for r in rows), ordered_swaps_150=swaps(rows),
                by_language=coverage(rows))


def cross_split(roles):
    report = {}
    for a, b in combinations(roles, 2):
        left, right = roles[a], roles[b]
        checks = {}
        for name, field in (("source", lambda r:r.key), ("id", lambda r:r.data["id"]),
                            ("family", lambda r:r.family), ("body", lambda r:r.body),
                            ("digit_masked", lambda r:r.words),
                            ("long_context", lambda r:r.context if len(r.context) >= 20 else None)):
            matches = {field(r) for r in left} & {field(r) for r in right}
            matches.discard(None)
            if matches:
                raise ValueError("cross-split " + name)
            checks[name] = 0
        for name, transform in (("phrase", normalized), ("phrase_masked", tokens)):
            known = {transform(c["text"]) for r in left for c in r.candidates}
            others = [transform(c["text"]) for r in right for c in r.candidates]
            checks[name] = dict(shared_distinct=len(known & set(others)), hits=sum(x in known for x in others),
                                total=len(others))
        report[f"{a}_vs_{b}"] = checks
    return report


def cues(rows):
    groups = defaultdict(lambda: defaultdict(Counter))
    total = Counter()
    for row in rows:
        if row.units < 150:
            continue
        for i, c in enumerate(row.candidates):
            active = c["status"] == "active"
            total[active] += 1
            fields = dict(source=row.key, language=row.language,
                          index_of_count=f"{i+1}/{len(row.candidates)}",
                          start_quarter=str(c["start"]*4//len(row.data["text"])+1),
                          length_words=str(phrase_units(c["text"])),
                          first_word=tokens(c["text"])[:1], phrase=normalized(c["text"]))
            for field, value in fields.items():
                groups[field][value][active] += 1
    summary = {}
    for field, buckets in groups.items():
        repeated = [x for x in buckets.values() if x.total() >= 5]
        summary[field] = dict(groups=len(buckets), repeated_groups=len(repeated),
                              observations=sum(x.total() for x in repeated),
                              majority_hits=sum(max(x.values()) for x in repeated),
                              pure_observations=sum(x.total() for x in repeated if len(x)==1),
                              mixed_groups=sum(len(x)==2 for x in buckets.values()))
        if field in ("source", "language", "index_of_count", "start_quarter"):
            summary[field]["cells"] = {k:dict(active=v[True], total=v.total()) for k,v in buckets.items()}
    return dict(candidates=total.total(), active=total[True], groups=summary)
