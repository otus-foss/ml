"""Find repeated text and related messages across all five shards."""

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import ceil


@dataclass(frozen=True)
class Message:
    location: str
    id: str
    family_id: str
    split: str
    text: str


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text.casefold()).split())


def exact_issues(messages):
    for key, issue in (
        (lambda m: m.id, "duplicate_id"),
        (lambda m: m.family_id, "family_leak"),
        (lambda m: m.text, "duplicate_text"),
        (lambda m: normalized(m.text), "normalized_duplicate"),
    ):
        for _, group in groupby(sorted(messages, key=key), key):
            matches = list(group)
            if len(matches) < 2:
                continue
            across = len({m.split for m in matches}) > 1
            if issue == "family_leak" and not across:
                continue
            if issue == "normalized_duplicate" and len({m.text for m in matches}) == 1:
                continue
            yield {
                "issue": issue,
                "locations": [m.location for m in matches],
                "cross_split": across,
            }


def trigrams(text):
    return {text[i : i + 3] for i in range(len(text) - 2)}


def near_matches(messages):
    texts = [normalized(m.text) for m in messages]
    templates = [re.sub(r"\d+", "#", text) for text in texts]
    grams = [trigrams(text) for text in texts]
    frequencies = Counter(gram for group in grams for gram in group)
    index = defaultdict(list)
    masked = defaultdict(list)
    for i, group in enumerate(grams):
        # A pair with Jaccard >= 0.70 must share at least 70% of this set.
        # Query one more gram than the maximum number that can be absent.
        minimum = ceil(len(group) * 7 / 10)
        prefix = sorted(group, key=frequencies.get)[: len(group) - minimum + 1]
        candidates = {j for gram in prefix for j in index[gram]}
        template = templates[i]
        candidates.update(masked[template])
        for j in sorted(candidates):
            if texts[i] == texts[j]:
                continue
            digits_only = templates[j] == template
            if not digits_only and not minimum <= len(grams[j]) <= len(group) * 10 // 7:
                continue
            shared = len(group & grams[j])
            total = len(group) + len(grams[j]) - shared
            if not digits_only and shared * 10 < total * 7:
                continue
            left, right = messages[j], messages[i]
            yield {
                "locations": [left.location, right.location],
                "cross_split": left.split != right.split,
                "same_family": left.family_id == right.family_id,
                "trigram_jaccard": round(shared / total, 4) if total else None,
                "same_number_template": digits_only,
            }
        for gram in group:
            index[gram].append(i)
        masked[template].append(i)
