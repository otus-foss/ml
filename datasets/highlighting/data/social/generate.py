"""Rebuild the social shard with Python 3.11+. A sealed shard is read-only."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
from tempfile import NamedTemporaryFile
import unicodedata

ROOT = Path(__file__).resolve().parent
LANGUAGES = ('en', 'de', 'fr', 'it')
STATUSES = {'active', 'completed', 'withdrawn', 'ambiguous', 'irrelevant'}
WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
TOKEN = re.compile(r"\{([ABQXY])\}")
READY = ROOT / 'READY'
# In these scenes both errands could already be finished before the outing.
PREPARATIONS = {
    'lookout', 'birds', 'soup', 'album', 'clay', 'quilt', 'puzzle', 'plants',
    'relay', 'bowling', 'move', 'shed', 'library', 'ferry', 'train', 'baths',
    'choir',
}


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def translations(filename):
    blocks = {}
    lines = (ROOT / filename).read_text(encoding='utf-8').splitlines()
    lines = iter(line for line in lines if line and not line.startswith('#'))
    for key in lines:
        check(key not in blocks, key)
        blocks[key] = {lang: next(lines) for lang in LANGUAGES}
    return blocks


SCENES = translations('scenes.txt')
STORIES = translations('stories.txt')
NOTES = translations('notes.txt')
UPDATES = translations('updates.txt')


def pick(seed, label, n):
    return int.from_bytes(sha256(f'{seed}/{label}'.encode()).digest()[:4], 'big') % n


def show_time(lang, minutes):
    hour, minute = divmod(minutes, 60)
    if lang == 'en':
        return f"{hour % 12 or 12}:{minute:02d} {'am' if hour < 12 else 'pm'}"
    if lang == 'fr':
        return f'{hour} h {minute:02d}' if minute else f'{hour} h'
    return f'{hour:02d}:{minute:02d}'


@dataclass(frozen=True)
class Draft:
    body: str
    states: dict


def build_draft(index, variant, language, scene_key):
    seed = f'{scene_key}/{variant // 2 if variant < 14 else variant}'
    title, lead, a, b, question, fact = SCENES[scene_key][language].split('|')
    key, hour = scene_key.split()
    check(fact.count('@') == 1 and question.endswith('?'), scene_key)
    times = [int(hour) * 60 + 15 * i for i in range(8)]
    i = pick(seed, 'start', len(times))
    j = (i + 1 + pick(seed, 'gap', len(times) - 1)) % len(times)
    content = {
        'A': a, 'B': b, 'Q': question[:-1].rstrip(),
        'X': fact.replace('@', show_time(language, times[i])),
        'Y': fact.replace('@', show_time(language, times[j])),
    }
    story = STORIES[key][language]
    # Each topic covers five adjacent scenes. Rotate the personal notes so
    # each family has several different contexts, shared by both pair members.
    slot = variant // 2 if variant < 14 else variant - 7
    offset = (slot + pick(key, 'note', 11)) % 11
    note_key = tuple(NOTES)[index // 5 if not offset else 9 + offset]
    note = NOTES[note_key][language]
    history = lead + ('\n\n' if pick(seed, 'break', 2) else ' ') + story
    context = (history, note) if pick(seed, 'sequence', 2) else (note, history)
    heading = title + '\n\n' if variant in (12, 13) or pick(seed, 'heading', 3) == 0 else ''
    alternate = pick(seed, 'phrasing', 2)

    def wording(name):
        if alternate and name + '_alt' in UPDATES:
            name += '_alt'
        return UPDATES[name][language].split('|')

    def background():
        size = pick(seed, 'size', 5)
        if size == 0:
            return context
        return (history if size == 1 else lead,)

    def sentence(symbol):
        ending = (' ?' if language == 'fr' else '?') if symbol == 'Q' else '.'
        return '{' + symbol + '}' + ending

    def pair(one, two):
        return (one, two) if pick(seed, 'reverse', 2) else (two, one)

    def lines(symbols, numbered=False):
        return '\n'.join((f'{num}. ' if numbered else '') + sentence(sym)
                         for num, sym in enumerate(symbols, 1))

    def compose(*parts, **states):
        body = heading + '\n\n'.join(part for part in parts if part)
        return Draft(body, states), content

    if variant < 14:
        group, winner = divmod(variant, 2)
        style = ('first', 'cross', 'maybe', 'before', 'reply', 'clock', 'calendar')[group]
        if style == 'cross' and key in PREPARATIONS:
            style = 'half'
        intro, *resolutions = wording(style)
        symbols = pair(*('AB', 'BA', 'AQ', 'AB', 'BQ', 'XY', 'XY')[group])
        loser_state = 'withdrawn'
        if style == 'half':
            loser_state = 'completed'
        elif style == 'maybe':
            loser_state = 'ambiguous'
        elif style == 'reply' and alternate:
            loser_state = 'irrelevant'
        states = {sym: 'active' if pos == winner else loser_state
                  for pos, sym in enumerate(symbols)}
        listing = lines(symbols, style in {'first', 'maybe', 'before', 'half'})
        resolution = resolutions[winner]
        if style == 'first':
            return compose(*background(), intro + '\n' + listing, resolution, **states)
        if style == 'half':
            return compose(context[0], intro, listing, context[1], resolution, **states)
        if style == 'cross':
            if alternate:
                return compose(note, intro, listing, resolution, history, **states)
            return compose(intro, listing, history, resolution, note, **states)
        if style == 'maybe':
            return compose(context[0], intro, listing, resolution, context[1], **states)
        if style == 'before':
            return compose(*background(), intro + ' ' + resolution, listing, **states)
        if style == 'reply':
            if alternate:
                return compose(intro, listing, resolution, *context, **states)
            return compose(note, intro, listing, history, resolution, **states)
        if style == 'clock':
            if not alternate:
                sentences = ' '.join(sentence(sym) for sym in symbols)
                return compose(*context, ' '.join((intro, sentences, resolution)), **states)
            return compose(*context, intro, listing, resolution, **states)
        if alternate:
            return compose(intro, resolution, listing, **states)
        return compose(intro, listing, resolution, **states)

    if variant == 14:
        intro, end = wording('done')
        return compose(*context, intro, lines(pair('A', 'B')), end,
                       A='completed', B='completed')
    if variant == 15:
        intro, end = wording('off')
        requests = lines(pair('A', 'Q'))
        if alternate:
            return compose(*background(), intro + ' ' + requests.replace('\n', ' '), end,
                           A='withdrawn', Q='withdrawn')
        return compose(*background(), intro, requests, end, A='withdrawn', Q='withdrawn')
    if variant == 16:
        intro, end = wording('unknown')
        return compose(*background(), intro, lines('XY'), end, X='ambiguous', Y='ambiguous')
    if variant == 17:
        intro, end = wording('old')
        return compose(history, intro, sentence('X'), end, note, X='irrelevant')
    if variant == 18:
        if alternate:
            return compose(*background(), sentence('Q') + ' ' + sentence('X'),
                           Q='active', X='active')
        return compose(sentence('Q'), *background(), sentence('X'), Q='active', X='active')
    if variant == 19:
        aside = wording('late')[pick(seed, 'aside', 4)]
        if alternate:
            return compose(history, sentence('X'), note, aside + ' ' + sentence('Q'),
                           X='active', Q='active')
        return compose(*context, aside + ' ' + sentence('Q'), Q='active')
    if variant == 20:
        if alternate:
            return compose(lead + ' ' + sentence('X'), X='active')
        return compose(sentence('X'), *background(), X='active')
    if variant == 21:
        intro, end, thanks, help_text = wording('both')
        requests = lines(pair('A', 'B'), pick(seed, 'number', 2))
        if pick(seed, 'form', 2):
            return compose(context[0], intro, requests, end, context[1],
                           A='active', B='active')
        return compose(thanks, help_text, requests, *context, A='active', B='active')
    if variant == 22:
        intro, error, change, correction = wording('changed')
        if pick(seed, 'correction', 2):
            return compose(intro, sentence('X'), *context, change if alternate else correction, sentence('Y'),
                           X='withdrawn', Y='active')
        return compose(history, intro, sentence('X'), error, sentence('Y'), note,
                       X='active', Y='withdrawn')
    if variant == 23:
        action = pair('A', 'B')[0]
        if alternate:
            return compose(history + ' ' + sentence(action), **{action: 'active'})
        return compose(*background(), sentence(action), **{action: 'active'})
    if variant == 24:
        return compose(*context)
    raise ValueError(variant)


def render(draft, content):
    text = ''
    previous = 0
    candidates = []
    for match in TOKEN.finditer(draft.body):
        symbol = match[1]
        text += draft.body[previous:match.start()]
        start = len(text)
        text += content[symbol]
        candidates.append(dict(start=start, end=len(text), text=content[symbol],
                               status=draft.states[symbol]))
        previous = match.end()
    text += draft.body[previous:]
    check(len(candidates) == len(draft.states), draft)
    spans = [without_status(c) for c in candidates if c['status'] == 'active']
    return text, spans, candidates


def without_status(candidate):
    return {key: candidate[key] for key in ('start', 'end', 'text')}


def rows():
    check(len(SCENES) == len(STORIES) == 50 and len(NOTES) == 20, 'source count')
    for index, scene in enumerate(SCENES):
        family = 'social-' + scene.split()[0]
        for language in LANGUAGES:
            for variant in range(25):
                draft, content = build_draft(index, variant, language, scene)
                text, spans, candidates = render(draft, content)
                identifier = sha256(f'{family}/{language}/{variant}'.encode()).hexdigest()[:20]
                yield dict(id='social-' + identifier, family_id=family, language=language,
                           split='train', text=text, spans=spans, candidates=candidates)


def validate(raw):
    records = [json.loads(line) for line in raw.splitlines()]
    check(len(records) == len({r['id'] for r in records}) ==
          len({r['text'] for r in records}) == 5000, 'record count or duplicate')
    check(len({r['family_id'] for r in records}) == 50, 'family count')
    check(Counter(r['language'] for r in records) == dict.fromkeys(LANGUAGES, 1250), 'language')
    groups = defaultdict(list)
    lengths = defaultdict(list)
    statuses = Counter()
    no_gold = 0
    late = 0
    for row in records:
        uid, lang, body = row['id'], row['language'], row['text']
        check(set(row) == {'id', 'family_id', 'language', 'split', 'text', 'spans', 'candidates'}, uid)
        check(row['split'] == 'train' and uid.startswith('social-')
              and row['family_id'].startswith('social-'), uid)
        check(body == body.strip() and unicodedata.is_normalized('NFC', body)
              and not re.search(r'[{}<>@|]|\n\n\n| +\n|\.\.|  ', body), uid)
        groups[row['family_id'], lang].append(row)
        lengths[lang].append(len(WORD.findall(body)))
        utf16 = body.encode('utf-16-le')
        for field in ('candidates', 'spans'):
            stop = 0
            for span in row[field]:
                a, b = span['start'], span['end']
                check(0 <= stop <= a < b <= len(body) and body[a:b] == span['text']
                      and span['text'] == span['text'].strip(), (uid, span))
                check((a == 0 or body[a-1].isspace()) and body[b:b+1] in {'.', '?', ' '}, uid)
                check(set(span) == {'start', 'end', 'text'} |
                      ({'status'} if field == 'candidates' else set()), uid)
                left = len(body[:a].encode('utf-16-le'))
                right = len(body[:b].encode('utf-16-le'))
                check(utf16[left:right].decode('utf-16-le') == span['text'], uid)
                stop = b
        active = [without_status(c) for c in row['candidates'] if c['status'] == 'active']
        check(row['spans'] == active, uid)
        statuses.update(c['status'] for c in row['candidates'])
        no_gold += not active
        late += any(s['start'] >= len(body) * .8 for s in active)
    check(set(statuses) == STATUSES, statuses)
    pairs = 0
    for family, members in groups.items():
        check(len(members) == 25, family)
        for index in range(0, 14, 2):
            left, right = members[index:index+2]
            a, b = left['candidates'], right['candidates']
            check(len(a) == len(b) == 2, family)
            check([c['text'] for c in a] == [c['text'] for c in b] and
                  left['spans'] == [without_status(a[0])] and
                  right['spans'] == [without_status(b[1])], family)
            check(max(abs(x['start'] - y['start']) for x, y in zip(a, b)) <= 12 and
                  abs(len(left['text']) - len(right['text'])) <= 12, family)
            pairs += 1
    print(f'{len(records)} unique records, {len(groups)} family-language groups, {pairs} matched pairs')
    print(dict(statuses), 'empty gold', no_gold, 'active in last fifth', late)
    for lang, counts in lengths.items():
        long = sum(n > 150 for n in counts)
        print(lang, 'over 150', long, 'min / median / max', min(counts), median(counts), max(counts))
        check(long >= 625, lang)
    return records


def atomic(path, raw):
    with NamedTemporaryFile(dir=ROOT, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


def main():
    raw = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n'
                  for row in rows()).encode('utf-8')
    validate(raw)
    digest = sha256(raw).hexdigest()
    output = ROOT / 'data.jsonl'
    if READY.exists():
        check(READY.read_text().strip() == digest, 'seal mismatch')
    elif not output.exists():
        atomic(output, raw)
    check(output.read_bytes() == raw, 'existing output differs')
    print('SHA256', digest)


if __name__ == '__main__':
    main()
