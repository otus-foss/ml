"""Build the travel training shard with Python 3.10+ and no dependencies."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parent
LANG = ('en', 'de', 'fr', 'it')
STATUS = dict(zip('+cw?i', ('active', 'completed', 'withdrawn', 'ambiguous', 'irrelevant')))
ORDER = (('first', 'second'), ('erste', 'zweite'), ('première', 'deuxième'), ('prima', 'seconda'))
MONTHS = (
    'January February March April May June July August September October November December',
    'Januar Februar März April Mai Juni Juli August September Oktober November Dezember',
    'janvier février mars avril mai juin juillet août septembre octobre novembre décembre',
    'gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre',
)
WORDS = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
OUTPUT = ROOT / 'data.jsonl'


def blocks(filename, size=4):
    entries = {}
    for block in (ROOT / filename).read_text(encoding='utf8').strip().split('\n\n'):
        key, *lines = block.splitlines()
        assert key.startswith('# ') and key[2:] not in entries and len(lines) == size, key
        entries[key[2:]] = lines
    return entries


def slots(family, seed, lang):
    day = 12 + seed % 17
    season = {
        'ski-pass': (0, 1, 2, 11), 'hut-route': (4, 5, 6), 'kayak-tide': (5, 6, 7),
        'sailing-course': (4, 5, 6, 7, 8), 'hotel-closure': (2, 3, 4),
    }.get(family, range(12))
    month = MONTHS[lang].split()[season[seed % len(season)]]
    date = f'{day}. {month}' if lang == 1 else f'{day} {month}'
    hour = {
        'night-key': 19, 'island-weather': 10, 'dining-car': 12, 'delayed-cruise': 10,
        'dive-boat': 9, 'replacement-coach': 14, 'kayak-tide': 10,
    }.get(family, 12)
    minute = 5 * (seed % 12)
    price = {
        'museum-slot': 10, 'campsite': 5, 'local-tax': 12, 'bag-locker': 4,
        'apartment-deposit': 200, 'car-hire': 300, 'missed-connection': 120,
        'hotel-split': 100, 'taxi-receipt': 12, 'lost-camera': 12, 'ticket-name': 12,
    }.get(family, 30)
    price += seed % 5 if price < 30 else (seed % 6) * 5
    if family in ('apartment-deposit', 'car-hire'):
        price += 20 * (seed % 5)
    n = 2 + seed % 6
    if family == 'local-tax':
        n = 12 + seed % 5
    if family in ('conference-rate', 'hotel-closure'):
        n = 2 + seed % 3
    if family == 'lost-camera':
        n = 3 + seed % 5
    later = 18 + seed % 4
    if family in ('replacement-coach', 'island-weather', 'kayak-tide', 'dive-boat'):
        later = hour + 4 + seed % 3
    assert later > hour + seed % 3 or family == 'night-key'
    return dict(date=date, time=f'{hour + seed % 3:02}:{minute:02}',
                later=f'{later:02}:{(minute + 15) % 60:02}', early=f'06:{minute:02}',
                price=(f'€{price}', f'{price} €', f'{price} €', f'{price} euro')[lang], n=n)


def message(layout, situation, detail, note, position):
    background = ' '.join(filter(None, (situation, detail)))
    orders = (
        (note, background, layout), (background, layout, note), (layout, background, note),
        (background, note, layout), (note, layout, background),
        (situation, detail, note, layout), (layout, note, background),
    )
    return '\n\n'.join(p for p in orders[position] if p)


def render(pattern, values, statuses):
    chunks = []
    candidates = []
    end = 0
    for part in re.split(r'(\{[abf]\})', pattern):
        if part in ('{a}', '{b}', '{f}'):
            key = part[1]
            phrase = values[key]
            body = phrase.rstrip('?').rstrip()
            end_of_span = end + len(body)
            candidates.append(dict(start=end, end=end_of_span, text=body, status=STATUS[statuses[key]]))
            piece = phrase if phrase.endswith('?') else phrase + '.'
        else:
            piece = part.format(**values)
        chunks.append(piece)
        end += len(piece)
    assert len(candidates) == sum(c != '-' for c in statuses.values())
    return ''.join(chunks), candidates


def gold(candidates):
    return [{k: c[k] for k in ('start', 'end', 'text')}
            for c in candidates if c['status'] == 'active']


def records():
    scenarios = blocks('scenarios.txt', 8)
    details = blocks('details.txt')
    requests = blocks('requests.txt')
    layouts = blocks('layouts.txt')
    notes = list(blocks('notes.txt').values())
    assert scenarios.keys() == details.keys() == requests.keys() and len(scenarios) == 50
    for i, (family, rows) in enumerate(scenarios.items()):
        for lang, language in enumerate(LANG):
            variant = 0
            long_index = 0
            for j, (spec, patterns) in enumerate(layouts.items()):
                name, labels, length, *options = spec.split()
                paired = options == ['pair']
                seed = 79 * i + 37 * j + 13
                values = slots(family, seed, lang)
                a, x, b, y, fact = rows[lang + 4].format(**values).split('|')
                choices = sha256(f'{family}/{name}'.encode()).digest()
                alt_a, alt_b = requests[family][lang].format(**values).split('|')
                if choices[1] % 2:
                    a = alt_a
                if choices[2] % 2:
                    b = alt_b
                if choices[0] % 2:
                    a, b, x, y = b, a, y, x
                background = rows[lang]
                detail = note = ''
                if length == 'long':
                    note = notes[(7 * i + 5 * long_index) % len(notes)][lang]
                    long_index += 1
                    detail = details[family][lang]
                elif (i + j) % 3 != 0:
                    background = ''
                pos = (i * 3 + j * 5) % 7
                pattern = message(patterns[lang].replace(r'\n', '\n'), background, detail, note, pos)
                for flip in range(1 + paired):
                    states = dict(zip('abf', labels))
                    if flip:
                        states['a'], states['b'] = states['b'], states['a']
                    phrases = dict(a=a, b=b, f=fact, x=x, y=y, p=(x, y)[flip], q=(y, x)[flip],
                                   keep=ORDER[lang][flip], drop=ORDER[lang][1 - flip])
                    text, candidates = render(pattern, phrases, states)
                    variant += 1
                    yield dict(id=f'travel-{family}-{language}-{variant:02}', family_id=f'travel-{family}',
                               language=language, split='train', text=text,
                               spans=gold(candidates), candidates=candidates)
            assert variant == 25


def encode():
    return b''.join((json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf8')
                    for r in records())


def validate(data):
    ids, texts = set(), set()
    groups, statuses, lengths, empty = Counter(), Counter(), Counter(), Counter()
    late = pairs = fitting = 0
    rows = [json.loads(line) for line in data.splitlines()]
    for row in rows:
        uid, family, lang, text = (row[k] for k in ('id', 'family_id', 'language', 'text'))
        assert uid.startswith(family + '-') and family.startswith('travel-') and uid not in ids
        assert lang in LANG and row['split'] == 'train' and text.strip() == text
        assert text == unicodedata.normalize('NFC', text) and not re.search(r'[<>{}]|\\n', text)
        normalized = ' '.join(text.casefold().split())
        assert normalized not in texts, uid
        texts.add(normalized)
        ids.add(uid)
        groups[family, lang] += 1
        for key in ('candidates', 'spans'):
            last = 0
            for item in row[key]:
                start, end = item['start'], item['end']
                assert 0 <= last <= start < end <= len(text)
                assert item['text'] == text[start:end] == item['text'].strip()
                assert not text[start-1:start].isalnum() and not text[end:end+1].isalnum()
                assert not unicodedata.combining(text[start]) and not unicodedata.combining(text[end])
                last = end
        active = []
        for c in row['candidates']:
            assert c['status'] in STATUS.values()
            statuses[c['status']] += 1
            if c['status'] == 'active':
                active.append({k: v for k, v in c.items() if k != 'status'})
        assert active == row['spans'] and row['candidates']
        units = len(WORDS.findall(text))
        lengths[lang, 'long' if units > 150 else 'short' if units < 75 else 'medium'] += 1
        empty[lang] += not active
        late += any(s['start'] >= .75 * len(text) for s in active)
        if units >= 150:
            fitting += sum(len(WORDS.findall(s['text'])) for s in active) <= units * 8 // 100
    assert len(rows) == 5000 and len(groups) == 200 and set(groups.values()) == {25}
    assert len({f for f, l in groups}) == 50
    assert len({re.sub(r'\d+', '0', text) for text in texts}) == len(texts)
    assert all(sum(groups[f, lang] for f, l in groups if l == lang) == 1250 for lang in LANG)
    assert all(lengths[l, 'long'] >= 625 for l in LANG)
    for base in range(0, len(rows), 25):
        for offset in range(base, base + 12, 2):
            r, s = rows[offset:offset + 2]
            assert (r['language'], r['family_id']) == (s['language'], s['family_id'])
            c1, c2 = r['candidates'], s['candidates']
            assert [c['text'] for c in c1] == [c['text'] for c in c2]
            assert abs(len(r['text']) - len(s['text'])) <= 15
            assert all(abs(a['start'] - b['start']) <= 15 for a, b in zip(c1, c2))
            changed = [(a, b) for a, b in zip(c1, c2) if a['status'] != b['status']]
            assert len(changed) == 2
            assert changed[0][0]['status'] == 'active'
            assert {a['status'] for a, b in changed} == {b['status'] for a, b in changed}
            assert changed[1][1]['status'] == 'active'
            pairs += 1
    print('Rows', len(rows), 'families', len(groups) // 4, 'pairs', pairs, 'late', late)
    print('Statuses', dict(statuses), 'no spans', dict(empty))
    for l in LANG:
        print(l, [lengths[l, key] for key in ('short', 'medium', 'long')])
    print('All spans within 8% on 150+ words', fitting, 'of',
          sum(len(WORDS.findall(r['text'])) >= 150 for r in rows))
    print('sha256', sha256(data).hexdigest())


def main():
    data = encode()
    validate(data)
    if sys.argv[1:] == ['--check']:
        assert OUTPUT.read_bytes() == data
        ready = ROOT / 'READY'
        if ready.exists():
            assert ready.read_text().strip() == sha256(data).hexdigest()
        return
    if sys.argv[1:] or (ROOT / 'READY').exists():
        raise SystemExit('Use --check for a read-only verification.')
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as staged:
        staged.write(data)
    Path(staged.name).replace(OUTPUT)


if __name__ == '__main__':
    main()
