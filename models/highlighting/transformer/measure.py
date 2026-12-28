"""Measure whole-phrase coverage and precision."""

from collections import Counter

from vendor.segmentation import CONDITION_RE, CORRECTION_RE, NEGATION_RE
from vendor.units import count_units
from vendor.utf16 import verify_utf16_span


def covers(p, g):
    return p[0] <= g[0] < g[1] <= p[1]


def supported(p, gold):
    return any(covers(p, g) and 2 * (g[1] - g[0]) >= p[1] - p[0] for g in gold)


def ratio(a, b):
    return a / b if b else None


def cmp_text(text):
    return text.strip().rstrip(".!?。！？").strip()


def stats(body, pred, gold, pct, excluded=()):
    text = body.text

    def phrase(interval):
        return verify_utf16_span(text, *interval)

    assert pred == sorted(pred) and all(p[1] <= q[0] for p, q in zip(pred, pred[1:]))
    cap = body.units * pct // 100
    used = sum(count_units(phrase(p)) for p in pred)
    assert used <= cap

    def overlap(p, g):
        return p[0] < g[1] and g[0] < p[1]

    def partial(p, g):
        return overlap(p, g) and not covers(p, g) and cmp_text(phrase(g)) != cmp_text(phrase(p))

    def lost_guard(p, g):
        return partial(p, g) and any(
            pattern.search(phrase(g)) and not pattern.search(phrase(p))
            for pattern in (NEGATION_RE, CONDITION_RE, CORRECTION_RE)
        )

    hits = [any(covers(p, g) for p in pred) for g in gold]
    feasible = [count_units(phrase(g)) <= cap for g in gold]
    return Counter(
        messages=1,
        obligations=len(gold),
        found=sum(hits),
        missed=len(gold) - sum(hits),
        feasible=sum(feasible),
        found_feasible=sum(h and f for h, f in zip(hits, feasible)),
        exact=sum(p in gold for p in pred),
        punctuation_normalized=sum(
            any(overlap(p, g) and cmp_text(phrase(g)) == cmp_text(phrase(p)) for g in gold)
            for p in pred
        ),
        selected=len(pred),
        supported=sum(supported(p, gold) for p in pred),
        partial=sum(any(partial(p, g) for g in gold) for p in pred),
        guard_proxy=sum(any(lost_guard(p, g) for g in gold) for p in pred),
        leaked=sum(any(overlap(p, g) for g in excluded) for p in pred),
        negative=not gold,
        false_alarms=not gold and bool(pred),
        abstained=not pred,
        used=used,
        cap=cap,
    )


def finish(c):
    return dict(
        c,
        precision=ratio(c["supported"], c["selected"]),
        recall=ratio(c["found"], c["obligations"]),
        exact_precision=ratio(c["exact"], c["selected"]),
        exact_recall=ratio(c["exact"], c["obligations"]),
        feasible_recall=ratio(c["found_feasible"], c["feasible"]),
        negative_abstention=ratio(c["negative"] - c["false_alarms"], c["negative"]),
    )
