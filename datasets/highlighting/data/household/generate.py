"""Build and check the private household shard using only the adjoining text files."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import random
import re
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parent
LANGUAGES = ("en", "de", "fr", "it")
TOPICS = ("repairs", "bookings", "supplies", "lending", "rounds")
ACTIVE, DONE, DROPPED, UNCLEAR, OTHER = ("active", "completed", "withdrawn", "ambiguous", "irrelevant")
STATUSES = {ACTIVE, DONE, DROPPED, UNCLEAR, OTHER}
WORDS = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
MONTHS = [
    ("April", "April", "avril", "aprile"),
    ("May", "Mai", "mai", "maggio"),
    ("June", "Juni", "juin", "giugno"),
    ("July", "Juli", "juillet", "luglio"),
    ("August", "August", "août", "agosto"),
    ("September", "September", "septembre", "settembre"),
]
# Options keep each price and time in a plausible range for its household.
PRICES = {
    'dishwasher': [16, 18, 22, 24, 26, 28, 30, 35],
    'latch': [85, 90, 95, 105, 110, 115, 125, 135],
    'tap': [90, 105, 120, 125, 140, 150, 160, 175],
    'guestroom': [30, 40, 50, 60, 70, 80, 90, 100],
    'pantry': [9, 10, 11, 12, 13, 14, 15, 16],
    'soap': [4, 5, 6, 7, 8, 9, 10, 12],
    'paper': [30, 35, 40, 45, 50, 55, 60, 65],
    'seedlings': [12, 15, 18, 20, 22, 25, 28, 30],
    'cart': [25, 30, 35, 40, 45, 50, 55, 60],
    'bottles': [3, 4, 5, 6, 7, 8, 9, 10],
}
TIMES = {
    "terrace": [21, 22, 23], "courtyard": [18, 19, 20],
    "laundry": [13, 14, 15, 16], "cardboard": [9, 10, 11, 12],
    "latch": [17, 18, 19, 20], "workbench": [17, 18, 19, 20],
}
DAYS = list(range(12, 26))


def blocks(filename):
    for block in (ROOT / filename).read_text(encoding='utf-8').strip().split('\n\n'):
        title, *content = block.splitlines()
        assert len(content) == 4 and title.startswith('[') and title.endswith(']')
        yield title[1:-1], content


STORIES = dict(blocks('households.txt'))
ALTERNATES = dict(blocks('variants.txt'))
DETAILS = dict(blocks('details.txt'))
BACKGROUND = defaultdict(list)
for topic, lines in blocks('context.txt'):
    BACKGROUND[topic].append(lines)
UPDATES = defaultdict(list)
for line in (ROOT / 'updates.txt').read_text(encoding='utf-8').splitlines():
    key, *lines = line.split('|')
    assert len(lines) == 4
    UPDATES[key].append(lines)
assert len(STORIES) == 25 and list(STORIES) == list(ALTERNATES) == list(DETAILS)
assert all(len(BACKGROUND[t]) == 2 for t in TOPICS)


def slots(key, i, seed, changed=None):
    rng = random.Random(f'household/{key}/{seed}')
    choices = {
        "day": DAYS, "month": list(range(6)), "hour": TIMES.get(key, list(range(13, 19))),
        "minute": [0, 15, 30, 45], "count": [2, 3, 4] if key != "blind" else [2, 3],
        "price": PRICES.get(key, [10, 15, 20]),
    }
    values = {k: rng.choice(options) for k, options in choices.items()}
    if changed:
        for mark, field in (('~', 'price'), ('%', 'count'), ('#', 'hour'), ('@', 'day'), ('^', 'day')):
            if mark in changed:
                values[field] = rng.choice([v for v in choices[field] if v != values[field]])
                break
        else:
            raise ValueError(changed)
    month = MONTHS[values['month']][i]

    def date(day):
        return f"{day}. {month}" if LANGUAGES[i] == 'de' else f"{day} {month}"

    h, m = values['hour'], values['minute']
    clock = (f"{h}:{m:02}", f"{h:02}.{m:02}", f"{h} h {m:02}" if m else f"{h} h", f"{h}:{m:02}")[i]
    return str.maketrans({'@': date(values['day']), '^': date(values['day'] + 3), '#': clock,
                          '%': str(values['count']), '~': str(values['price'])})


@dataclass(frozen=True)
class Phrase:
    text: str
    status: str


def render(parts):
    text = ''
    candidates = []
    for part in parts:
        if isinstance(part, Phrase):
            span = part.text.rstrip(' .?!')
            start = len(text)
            candidates.append(dict(start=start, end=start + len(span), text=span, status=part.status))
            text += part.text
        else:
            text += part
    gold = [{k: c[k] for k in ('start', 'end', 'text')} for c in candidates if c['status'] == ACTIVE]
    return text, gold, candidates


def paragraphs(*groups):
    result = []
    for group in groups:
        if not group:
            continue
        if result:
            result.append('\n\n')
        result.extend(group)
    return result


# Each entry renders twice with the same requests and opposite outcomes.
PAIRS = [
    ('done', DONE), ('drop', DROPPED), ('pre', DONE), ('only', DROPPED),
    ('uncertain', UNCLEAR), ('number', DROPPED), ('old', OTHER),
    ('named', DONE), ('named', DONE), ('named', DONE),
    ('local', DONE), ('local', DROPPED),
]
# Each case uses original task indices so swapping order never swaps the completion evidence.
EXTRAS = [
    'direct', 'direct', 'tail', 'tail', 'single', 'single', 'late', 'late',
    'finished', 'cancelled', 'unclear', 'irrelevant', 'both_done', 'both_drop',
    'both_unknown', 'both_old', 'fact', 'stale', 'conflict', 'withdrawn_fact',
    'correction', 'correction', 'redirect', 'redirect', 'resolved', 'split',
]
NOTES = {DONE: 'self', DROPPED: 'drop', UNCLEAR: 'uncertain', OTHER: 'irrelevant', ACTIVE: 'keep'}
assert len(PAIRS) * 2 + len(EXTRAS) == 50


def compose(index, key, n, i):
    pair = n < len(PAIRS) * 2
    case = n // 2 if pair else n - len(PAIRS)
    rng = random.Random(f"layout/{key}/{case}")
    table = slots(key, i, case)

    def note(kind):
        return rng.choice(UPDATES[kind])[i]

    intro, history, a, b, x, y, fact = STORIES[key][i].split('|')
    alt_a, alt_b, alt_fact = ALTERNATES[key][i].split('|')
    forms = ((a, alt_a), (b, alt_b))
    order = [0, 1]
    rng.shuffle(order)
    actions = [rng.choice(forms[j]).translate(table) for j in order]
    evidence = [(x, y)[j].translate(table) for j in order]
    raw_fact = rng.choice([fact, alt_fact])
    current = Phrase(raw_fact.translate(table), ACTIVE)
    # Use whole passages. The short versions can be just the update itself.
    extended = (case * 7 + index * 3) % 19 < 13
    extra = rng.choice(BACKGROUND[TOPICS[index // 5]])[i]
    detail = DETAILS[key][i]
    if extended and (case + index) % 2:
        body = rng.choice([paragraphs([intro], [history], [detail]),
                           paragraphs([intro, ' ', history], [detail]),
                           paragraphs([intro], [history, ' ', detail])])
    elif extended:
        body = rng.choice([paragraphs([intro], [history], [extra]),
                           paragraphs([extra], [intro], [history]),
                           paragraphs([intro, ' ', history], [extra])])
    else:
        body = rng.choice([[], [intro], [intro], paragraphs([intro], [history])])
    separator = rng.choice([' ', '\n', '\n\n'])

    def item(j, step=ACTIVE):
        return Phrase(actions[j], step)

    def tasks(statuses, numbered=False):
        if numbered:
            return ['1. ', item(0, statuses[0]), '\n2. ', item(1, statuses[1])]
        return [item(0, statuses[0]), separator, item(1, statuses[1])]

    def insert_fact(groups, inline=None):
        # A cancelled handover can make a related collection date misleading.
        place = rng.randrange(4)
        if place >= 2 or key in ('crates', 'seedlings', 'chairs'):
            return groups
        if inline is None:
            groups.insert(0 if place == 0 else len(groups), [current])
        else:
            paragraph, pivot, gap = inline
            paragraph[pivot:pivot] = [gap, current]
        return groups

    if pair:
        mode, status = PAIRS[case]
        closed = n % 2
        role = ('first', 'second')[closed]
        states = [ACTIVE, ACTIVE]
        states[closed] = status
        requests = tasks(states, mode == 'number' or rng.random() < .32)
        if mode in ('only', 'pre'):
            main = [note(role + '_' + mode), '\n', *requests]
        elif mode == 'local':
            # Pick both wordings before assigning either to a position.
            comments = {s: note(NOTES[s]) for s in (status, ACTIVE)}
            main = paragraphs(*[[item(j, s), ' ', comments[s]] for j, s in enumerate(states)])
        else:
            start = [note('list'), '\n'] if rng.random() < .65 else []
            if mode == 'named':
                closing = [evidence[closed], ' ', note('other')] if case != 8 else [evidence[closed]]
            else:
                closing = [note(role + '_' + mode)]
            if rng.random() < .55:
                closing.insert(0, note('checked') + ' ')
            main = paragraphs(start + requests, closing)
        # Put a fact between requests only when the update doesn't use ordinal references.
        middle = None
        if mode == 'local':
            middle = main, main.index('\n\n'), '\n\n'
        if mode == 'named':
            middle = main, main.index(item(0, states[0])) + 1, ' '
        groups = insert_fact([body, main] if rng.random() < .56 else [main, body], middle)
    else:
        mode = EXTRAS[n - 2 * len(PAIRS)]
        if mode in ('direct', 'tail'):
            if mode == 'tail':
                groups = [[item(0)], body, [note('late'), ' ', item(1)]]
            else:
                main = [note('list'), '\n', *tasks([ACTIVE, ACTIVE], rng.random() < .5)]
                groups = rng.choice([[main, body], [body, main]])
            groups = insert_fact(groups)
        elif mode in ('single', 'late'):
            groups = [[item(0)], body] if mode == 'single' else [body, [note('late'), ' ', item(0)]]
            if rng.random() < .48:
                groups.insert(0 if mode == 'late' else len(groups), [current])
        elif mode in ('finished', 'cancelled', 'unclear', 'irrelevant'):
            status = dict(finished=DONE, cancelled=DROPPED, unclear=UNCLEAR, irrelevant=OTHER)[mode]
            result = evidence[0] if status == DONE else note(NOTES[status])
            start = [] if status in (OTHER, UNCLEAR) else [note('checked'), ' ']
            groups = [body, [item(0, status)], start + [result]]
        elif mode.startswith('both_'):
            s = dict(both_done=DONE, both_drop=DROPPED, both_unknown=UNCLEAR, both_old=OTHER)[mode]
            groups = [body, tasks([s, s], True), [note(mode)]]
            if rng.random() < .5:
                groups.insert(0 if index % 2 else len(groups), [Phrase(current.text, OTHER), ' ', note('old_fact')])
        elif mode == 'fact':
            groups = [[current], body] if rng.random() < .5 else [body, [current]]
        elif mode in ('stale', 'conflict', 'withdrawn_fact'):
            s = dict(stale=OTHER, conflict=UNCLEAR, withdrawn_fact=DROPPED)[mode]
            update = {OTHER: 'old_fact', UNCLEAR: 'uncertain_fact', DROPPED: 'wrong_fact'}[s]
            groups = [body, [Phrase(current.text, s), ' ', note(update)]]
        elif mode == 'correction':
            previous = Phrase(raw_fact.translate(slots(key, i, case, raw_fact)), DROPPED)
            if (n + index) % 2:
                groups = [[current], [note('discard_fact'), '\n', previous]]
            else:
                groups = [[previous], [note('replaced'), ' ', current]]
            groups.insert(rng.choice([0, 2]), body)
        elif mode == 'redirect':
            j = next(j for j in order if any(mark in forms[j][0] for mark in '@%#~'))
            wording = rng.choice(forms[j])
            previous = Phrase(wording.translate(slots(key, i, case, wording)), DROPPED)
            corrected = Phrase(wording.translate(table), ACTIVE)
            if (n + index) % 2:
                groups = [[corrected], [note('discard_request'), '\n', previous]]
            else:
                groups = [[previous], [note('instead'), ' ', corrected]]
            groups.insert(rng.choice([0, 2]), body)
        elif mode == 'resolved':
            closed = [item(0, DONE), ' ', note('checked'), ' ', evidence[0]]
            groups = [body, closed, [current]] if index % 2 else [[current], body, closed]
        elif mode == 'split':
            cancelled = [item(0, DROPPED), ' ', note('drop')]
            groups = [cancelled, body, [note('late'), ' ', item(1)]] if index % 2 == 0 else [
                [item(1)], body, cancelled]
        else:
            raise AssertionError(mode)
    text, spans, candidates = render(paragraphs(*groups))
    lang = LANGUAGES[i]
    family = f'household-{key}'
    ident = f'{family}-{lang}-{n:02}'
    return dict(id=ident, family_id=family, language=lang, split='train', text=text, spans=spans, candidates=candidates)


def generate():
    for index, key in enumerate(STORIES):
        for n in range(50):
            for i in range(4):
                yield compose(index, key, n, i)


def validate(rows):
    if not __debug__:
        raise RuntimeError('Validation requires assertions')
    assert len(rows) == 5000
    assert Counter(r['language'] for r in rows) == {lang: 1250 for lang in LANGUAGES}
    assert Counter((r['family_id'], r['language']) for r in rows) == {
        ('household-' + key, lang): 50 for key in STORIES for lang in LANGUAGES}
    ids, bodies, pairs = set(), {}, {}
    for row in rows:
        ident, text = row['id'], row['text']
        assert ident.startswith(row['family_id'] + '-') and ident not in ids
        assert row['split'] == 'train' and row['family_id'].startswith('household-')
        assert text and text == text.strip() and unicodedata.is_normalized('NFC', text)
        assert not re.search(r'[<>@#%~^|]|\n\n\n|  ', text), (ident, text)
        assert text not in bodies, (bodies.get(text), ident, text)
        ids.add(ident)
        bodies[text] = ident
        for key in ('spans', 'candidates'):
            cursor = 0
            for span in row[key]:
                start, end = span['start'], span['end']
                assert cursor <= start < end <= len(text) and text[start:end] == span['text']
                assert span['text'] == span['text'].strip() and '\n' not in span['text']
                assert not unicodedata.combining(text[start])
                assert end == len(text) or not unicodedata.combining(text[end])
                cursor = end
        assert all(c['status'] in STATUSES for c in row['candidates'])
        assert row['spans'] == [dict(start=c['start'], end=c['end'], text=c['text'])
                               for c in row['candidates'] if c['status'] == ACTIVE]
        n = int(ident.split('-')[-1])
        if n < len(PAIRS) * 2:
            pair_key = row['family_id'], row['language'], n // 2
            if n % 2 == 0:
                pairs[pair_key] = row['candidates']
            else:
                left = pairs.pop(pair_key)
                right = row['candidates']
                assert [c['text'] for c in left] == [c['text'] for c in right]
                diff = [(a['status'], b['status']) for a,b in zip(left,right) if a['status'] != b['status']]
                expected = PAIRS[n // 2][1]
                assert diff == [(expected, ACTIVE), (ACTIVE, expected)]
    assert not pairs
    for offset in range(0, len(rows), 4):
        translations = rows[offset:offset + 4]
        assert tuple(r['language'] for r in translations) == LANGUAGES
        assert len({r['family_id'] for r in translations}) == 1
        assert len({tuple(c['status'] for c in r['candidates']) for r in translations}) == 1
    counts = Counter(c['status'] for row in rows for c in row['candidates'])
    assert set(counts) == STATUSES
    print('Status counts', counts)
    for lang in LANGUAGES:
        part = [r for r in rows if r['language'] == lang]
        words = sorted(len(WORDS.findall(r['text'])) for r in part)
        print(lang, len(part), 'over 150', sum(w > 150 for w in words),
              'min median max', words[0], words[len(part)//2], words[-1],
              'empty gold', sum(not r['spans'] for r in part))
        assert sum(w > 150 for w in words) >= len(part) // 2


def atomic_write(path, payload):
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true', help='Create a new data.jsonl without replacing files')
    args = parser.parse_args()
    target = ROOT / 'data.jsonl'
    rows = list(generate())
    validate(rows)
    payload = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows).encode()
    print('SHA256', sha256(payload).hexdigest())
    if args.write:
        if (ROOT / 'READY').exists():
            raise FileExistsError('Shard already sealed')
        atomic_write(target, payload)
    if target.exists():
        assert target.read_bytes() == payload
        assert [json.loads(line) for line in target.read_bytes().splitlines()] == rows
        print('All records match the saved file.')


if __name__ == '__main__':
    main()
