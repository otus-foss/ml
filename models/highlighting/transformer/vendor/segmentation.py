"""Whole-meaning candidate span generation with strict semantic and boundary invariants.

Every candidate span is an exact half-open Python code-point slice [start, end) of the
original text that:
- never overlaps excluded intervals (quotes, signatures, boilerplate)
- never splits a link, grapheme cluster, or UTF-16 surrogate pair
- never drops a negation, condition, or correction qualifier from its clause/sentence
- never emits standalone heading labels ending in a colon
- never leaves unbalanced brackets or quotes
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .units import count_units
from .utf16 import Interval, intervals_overlap, merge_intervals, snap_grapheme_bounds, subtract_intervals

# Matches URLs and email addresses (aligned with Otus Mail TextLink.kt).
_TEXT_LINK_RE = re.compile(
    r"\b[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63})+|\bhttps?://[^\s<>\"]+|\bwww\.[^\s<>\"]+",
    re.IGNORECASE,
)
_LINK_SENTENCE_END = ".,;:!?'*_]}"

# Common abbreviations that must not trigger a sentence split.
_ABBREV_RE = re.compile(
    r"(?:^|[\s(\[\"'])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|No|Nr|Fig|vs|etc|e\.g|i\.e|ca|bzw|u\.a|d\.h|z\.B|"
    r"Jan|Feb|Mar|Apr|Aug|Sep|Sept|Oct|Nov|Dec|Mon|Tue|Wed|Thu|Fri|Sat|Sun|"
    r"Mio|Mrd|Inc|Ltd|Corp|Dept|Ref|Tel|Ext|Approx|P\.S|N\.B|a\.m|p\.m|U\.S|U\.K)\.$",
    re.IGNORECASE,
)

# Ordinal day numbers (e.g. German "19. Mai", "21. Mai", "3. Oktober") must not split sentences.
_ORDINAL_DAY_RE = re.compile(r"(?:^|[\s(\[\"'])(?:[1-9]|[12]\d|3[01])\.$")
_ORDINAL_NEXT_RE = re.compile(
    r"^(?:Januar|Jänner|Februar|März|Maerz|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember|"
    r"Jan|Feb|Mär|Apr|Jun|Jul|Aug|Sep|Sept|Okt|Nov|Dez|"
    r"January|February|March|May|June|July|October|December|"
    r"OG|Stock|Etage|Platz|Klasse|Quartal|Halbjahr)\b",
    re.IGNORECASE,
)

# Multilingual negation, condition, and correction cues.
NEGATION_RE = re.compile(
    r"(?:"
    r"\b(?:not|no|never|none|neither|nor|without|cannot|can't|won't|wouldn't|shouldn't|couldn't|"
    r"don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|mustn't|"
    r"no longer|do not|does not|did not|will not|must not|avoid|stop|refrain|"
    r"cancel(?:led|ed)?|revoke[ds]?|deny|denied|reject(?:ed)?)\b|"
    r"\b(?:nicht|kein|keine|keinen|keinem|keiner|niemals|nie|ohne|nicht mehr|keinesfalls|"
    r"weder|noch|abgesagt|storniert|vermeiden|entfällt)\b|"
    r"\b(?:ne\b.{1,30}\b(?:pas|plus|jamais|aucun|aucune|rien)|sans|jamais|annul[eé]e?s?|refus[eé]e?s?)\b|"
    r"\b(?:non|mai|senza|nessun[oa]?|annullat[oa]|rifiutat[oa])\b|"
    r"\b(?:no|nunca|jam[aá]s|sin|ning[uú]n[oa]?|tampoco|cancelad[oa]|rechazad[oa])\b|"
    r"\b(?:niet|geen|nooit|zonder|geannuleerd)\b|"
    r"\b(?:não|nunca|sem|nenhum|cancelad[oa])\b|"
    r"\b(?:не|нет|никогда|без|отмен[её]н[аоы]?)\b|"
    r"(?:不要|不能|不可|不得|不会|没有|没|未|勿|不再|取消|拒绝|无需)|"
    r"(?:ない|ません|ず|禁止|中止|キャンセル|取り消し|不可|不要)|"
    r"(?:않|못|없|금지|취소|불필요)|"
    r"(?:لا|لم|لن|ليس|بدون|ملغ[ىي])"
    r")",
    re.IGNORECASE,
)

# Restrictive condition / exception cues (must NOT be dropped when restricting a clause).
CONDITION_RE = re.compile(
    r"(?:"
    r"\b(?:if|unless|only if|provided(?: that)?|as long as|except(?: for| when| if)?|"
    r"until|before|once|whenever|in case|should you|failing which|subject to|contingent on|depending on)\b|"
    r"\b(?:falls|wenn|sofern|sobald|solange|außer|es sei denn|bis|bevor|vorausgesetzt|sollten)\b|"
    r"\b(?:si|sauf|à moins que|pourvu que|tant que|avant que|jusqu'à ce que|en cas de|dès que)\b|"
    r"\b(?:se|a meno che|salvo|tranne|purch[eé]|prima che|fino a)\b|"
    r"\b(?:si|salvo|a menos que|siempre que|antes de|hasta que|en caso de)\b|"
    r"\b(?:als|tenzij|mits|voordat|totdat)\b|"
    r"\b(?:если|пока не|при условии|кроме)\b|"
    r"(?:如果|若|除非|只要|一旦|直到|万一|仅当)|"
    r"(?:もし|場合|なら|なければ|ない限り|のみ)|"
    r"(?:만약|경우|않으면|만)|"
    r"(?:إذا|إن|إلا إذا|بشرط)"
    r")",
    re.IGNORECASE,
)

# Consequence connectors (e.g., ", otherwise the truck misses dispatch").
_CONSEQUENCE_SEP_RE = re.compile(
    r",\s+(?:otherwise|or else|sonst|andernfalls|sinon|altrimenti|de lo contrario|anders|иначе)\b",
    re.IGNORECASE,
)

# Causal / background explanation separators whose trailing clause can be safely trimmed.
_CAUSAL_SEP_RE = re.compile(
    r"(?:,\s+|\s+)(?:because|since|so that|denn|weil|damit|sodass|car|parce que|puisque|afin que|"
    r"perch[eé]|poich[eé]|cos[iì]|porque|ya que|para que|omdat|потому что|так как)\b",
    re.IGNORECASE,
)

CORRECTION_RE = re.compile(
    r"(?:"
    r"\b(?:actually|instead(?: of)?|rather than|correction|corrected|erratum|updated|update:|"
    r"rescheduled|moved (?:from|to)|changed (?:from|to)|postponed|delayed|rebooked|replaced (?:by|with)|"
    r"disregard|ignore the (?:previous|earlier|last)|wrong|mistake|typo|no longer|now at|now on|"
    r"new time|new date|new room|new gate|new link|supersedes)\b|"
    r"\b(?:stattdessen|statt|korrektur|terminänderung|geändert|verschoben|verlegt|aktualisiert|"
    r"bitte ignorieren|neuer termin|neue uhrzeit|nicht mehr|jetzt um|jetzt am|abweichend)\b|"
    r"\b(?:en fait|au lieu de|correction|modifi[eé]|d[eé]plac[eé]|report[eé]|mis à jour|"
    r"nouvelle date|nouvel horaire|ne .* plus|ignorer le pr[eé]c[eé]dent)\b|"
    r"\b(?:invece|correzione|spostat[oa]|modificat[oa]|rinviat[oa]|aggiornat[oa]|nuova data|nuovo orario)\b|"
    r"\b(?:en lugar de|en vez de|correcci[oó]n|cambiad[oa]|movid[oa]|pospuest[oa]|reprogramad[oa]|"
    r"actualizad[oa]|nueva fecha|nueva hora)\b|"
    r"\b(?:вместо|исправление|перенесен[аоы]?|изменен[аоы]?|обновлен[аоы]?)\b|"
    r"(?:改为|改到|变更|更改|更正|推迟|延期|提前|改期|原定|不再|新时间|新地点)|"
    r"(?:変更|訂正|延期|中止|代わり|ではなく|新しい日程|新しい時間)|"
    r"(?:변경|정정|연기|대신|새로운 시간)|"
    r"(?:بدلاً من|تصحيح|تأجيل|تم تغيير|تم نقل)"
    r")",
    re.IGNORECASE,
)

# Leading symbol/emoji + discourse/alert prefix that can be stripped when the remaining clause is complete.
_DISCOURSE_LEADIN_RE = re.compile(
    r"^(?:[\U00010000-\U0010FFFF\u2600-\u27BF\uFE0F\u200D]+\s*)?"
    r"(?:"
    r"(?:just )?(?:a )?(?:quick )?(?:heads[- ]up|note|reminder|fyi|update|follow[- ]up)\s*[:,]\s+|"
    r"(?:action required|urgent|important|notice|attention)\s*[:,]\s+|"
    r"(?:please )?note that\s+|"
    r"(?:as )?(?:discussed|mentioned|agreed|requested)(?: earlier| yesterday| today)?\s*,\s+|"
    r"(?:for your information|fyi|to clarify|for clarity|in short|bottom line|tl;dr)\s*[:,]\s+|"
    r"(?:zur info|kurzer hinweis|kurzes update|hinweis|erinnerung|wichtig|wichtige terminänderung|terminänderung|achtung|wie besprochen)\s*[:,]\s+|"
    r"(?:pour info|rappel|remarque|action requise|important|urgent|comme convenu)\s*[:,]\s+|"
    r"(?:nota|recordatorio|aviso|acci[oó]n requerida|importante|urgente)\s*[:,]\s+|"
    r"(?:avviso|importante|urgente|azione richiesta)\s*[:,]\s+|"
    r"(?:ただし、|なお、|ちなみに、|ご連絡ですが、|重要[:：]\s*|要対応[:：]\s*)|"
    r"(?:顺便说一下，|请注意，|提醒[:：]\s*|重要[:：]\s*)"
    r")",
    re.IGNORECASE,
)

# Leading conditional starter (for safe extraction of a self-contained conditional clause before comma).
_LEADING_COND_START_RE = re.compile(
    r"^(?:unless|if|only if|provided(?: that)?|falls|wenn|sofern|sollten|si|se|a meno che|если|如果|除非|もし)",
    re.IGNORECASE,
)

# Target clause in a "moved/changed from OLD to NEW" supersession sentence.
_TARGET_CHANGE_RE = re.compile(
    r"(?:"
    r"\b(?:auf\s+.{4,80}?\s+(?:verschoben|verlegt|geändert))|"
    r"\b(?:to\s+.{4,80}?(?:at|in|on)\s+.{2,40})|"
    r"\b(?:moved to\s+.{4,90})|"
    r"\b(?:changed to\s+.{4,90})|"
    r"\b(?:déplac[eé]e?\s+(?:au|à)\s+.{4,90})|"
    r"\b(?:spostat[oa]\s+a\s+.{4,90})"
    r")",
    re.IGNORECASE,
)

# Continuation markers linking sentence i+1 directly to sentence i (for safe 2-sentence pairs).
_CONTINUATION_START_RE = re.compile(
    r"^(?:"
    r"(?:instead|otherwise|however|still,|rather|it (?:is now|was moved|moved|has been)|"
    r"we (?:moved|changed|rescheduled)|please (?:use|ignore|disregard)|this (?:replaces|overrides|means)|"
    r"wait until|do not|don't)\b|"
    r"(?:stattdessen|sonst|andernfalls|es findet jetzt|bitte nutzen sie|bitte ignorieren)|"
    r"(?:au lieu de|sinon|cependant|il est maintenant|veuillez utiliser)|"
    r"(?:en su lugar|de lo contrario|ahora ser[aá])|"
    r"(?:代わり|その代わり|変更後|新しい)|"
    r"(?:改为|否则|新时间|请改用)"
    r")",
    re.IGNORECASE,
)

# Dangling starts that must not begin an extracted sub-clause alone.
_DANGLING_START_RE = re.compile(
    r"^(?:and|or|but|yet|so|nor|which|that|who|whom|whose|otherwise|instead|however|therefore|thus|"
    r"und|oder|aber|sonst|jedoch|et|ou|mais|sinon|cependant|y|o|pero|e|o|ma)\b",
    re.IGNORECASE,
)

_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•▪◦–—]|\d{1,2}[.)]|[a-zA-Z][.)])\s+")
_LIST_LINE_START_RE = re.compile(r"^\s*(?:[-*•▪◦–—]|\d{1,2}[.)])\s+")
_ACTION_OR_TIME_HINT_RE = re.compile(
    r"(?:\b(?:please|approve|confirm|request|submit|send|sign|pay|reply|bring|register|verify|update|before|by|until|at\s+\d{1,2}:\d{2})\b|"
    r"\b(?:bitte|bestätigen|bringen|senden|unterschreiben|bis|um\s+\d{1,2}[:.]\d{2})\b|"
    r"\b(?:merci|veuillez|confirmer|envoyer|avant)\b|\d{1,2}[:h]\d{2}|まで|之前)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CandidateSpan:
    start: int
    end: int
    text: str
    units: int
    para_index: int
    para_count: int
    sent_index: int
    sent_count: int
    sent_in_para: int
    is_bullet: bool
    is_subclause: bool
    is_pair: bool
    has_emphasis: bool
    emphasis_coverage: float
    has_link: bool
    has_negation: bool
    has_condition: bool
    has_correction: bool
    parent_start: int
    parent_end: int


def detect_text_links(text: str) -> list[Interval]:
    """Find plain-text URLs and email addresses with exact code-point bounds."""
    out: list[Interval] = []
    for m in _TEXT_LINK_RE.finditer(text):
        raw = m.group(0)
        ends = _LINK_SENTENCE_END if "(" in raw else _LINK_SENTENCE_END + ")"
        shown = raw.rstrip(ends)
        if shown:
            out.append((m.start(), m.start() + len(shown)))
    return out


def _index_inside_any(pos: int, intervals: Sequence[Interval]) -> bool:
    for s, e in intervals:
        if s < pos < e:
            return True
        if s >= pos:
            break
    return False


def _balanced_enclosures(s: str) -> bool:
    pairs = [("(", ")"), ("[", "]"), ("{", "}"), ("«", "»"), ("「", "」"), ("（", "）"), ("【", "】")]
    for op, cl in pairs:
        depth = 0
        for ch in s:
            if ch == op:
                depth += 1
            elif ch == cl:
                depth -= 1
                if depth < 0:
                    return False
        if depth != 0:
            return False
    if s.count('"') % 2 != 0:
        return False
    return True


def _trim_span(text: str, start: int, end: int) -> Interval | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    m = _BULLET_PREFIX_RE.match(text[start:end])
    if m:
        start += m.end()
        while start < end and text[start].isspace():
            start += 1
    if start >= end:
        return None
    start, end = snap_grapheme_bounds(text, start, end)
    return (start, end) if end > start else None


def _split_paragraphs_in_segment(text: str, seg_start: int, seg_end: int) -> list[tuple[int, int, bool]]:
    """Split an active segment into logical paragraphs or bullet items with exact offsets."""
    results: list[tuple[int, int, bool]] = []
    pos = seg_start
    lines: list[tuple[int, int]] = []
    for chunk in text[seg_start:seg_end].splitlines(keepends=True):
        end = pos + len(chunk)
        lines.append((pos, end))
        pos = end
    if pos < seg_end:
        lines.append((pos, seg_end))

    cur_start: int | None = None
    cur_end: int = seg_start
    cur_bullet = False

    def flush() -> None:
        nonlocal cur_start, cur_bullet
        if cur_start is not None:
            trimmed = _trim_span(text, cur_start, cur_end)
            if trimmed is not None:
                results.append((trimmed[0], trimmed[1], cur_bullet))
        cur_start = None
        cur_bullet = False

    for ls, le in lines:
        raw = text[ls:le]
        stripped = raw.strip()
        if not stripped:
            flush()
            continue
        is_bullet_line = bool(_LIST_LINE_START_RE.match(raw))
        if is_bullet_line:
            flush()
            cur_start = ls
            cur_end = le
            cur_bullet = True
        elif cur_start is not None and text[cur_start:cur_end].rstrip().endswith(":") and count_units(text[cur_start:cur_end]) <= 8:
            flush()
            cur_start = ls
            cur_end = le
            cur_bullet = False
        else:
            if cur_start is None:
                cur_start = ls
                cur_bullet = False
            cur_end = le
    flush()
    return results


def _split_sentences_in_block(
    text: str,
    block_start: int,
    block_end: int,
    links: Sequence[Interval],
) -> list[Interval]:
    """Split a paragraph/item into sentences without breaking URLs, dates, numbers, or abbreviations."""
    sentences: list[Interval] = []
    cur = block_start
    i = block_start

    while i < block_end:
        ch = text[i]
        is_cjk_end = ch in "。！？"
        is_latin_end = ch in ".!?؟"

        if is_cjk_end or is_latin_end:
            if _index_inside_any(i, links):
                i += 1
                continue
            # Skip decimal numbers and European numeric dates like 12.50, 7.40, 28.12.2026.
            if ch == "." and i > block_start and i + 1 < block_end and text[i - 1].isdigit() and text[i + 1].isdigit():
                i += 1
                continue
            # Skip ellipsis '...'
            if ch == "." and i + 1 < block_end and text[i + 1] == ".":
                i += 1
                continue
            # Skip abbreviations (Dr., Mr., e.g., z.B., P.S.) and ordinal dates (19. Mai, 21. Mai).
            if ch == ".":
                window = text[max(block_start, i - 16) : i + 1]
                if _ABBREV_RE.search(window):
                    i += 1
                    continue
                if _ORDINAL_DAY_RE.search(window):
                    after_ws = text[i + 1 : min(block_end, i + 24)].lstrip()
                    if _ORDINAL_NEXT_RE.match(after_ws):
                        i += 1
                        continue
                if i >= block_start + 1 and text[i - 1].isalpha() and (i - 2 < block_start or text[i - 2].isspace()):
                    if i + 2 < block_end and text[i + 1].isspace() and text[i + 2].isupper():
                        i += 1
                        continue

            # Skip ?/! inside inline quotation marks when the sentence continues in lowercase
            # (e.g. 'Die Frage «Stimmen alle Namen?» taucht in den Unterlagen auf.').
            if ch in "!?" and i + 1 < block_end and text[i + 1] in "\"'”’»」）】":
                after_q = i + 2
                while after_q < block_end and text[after_q].isspace():
                    after_q += 1
                if after_q < block_end and text[after_q].islower():
                    i += 1
                    continue

            end_pos = i + 1
            while end_pos < block_end and text[end_pos] in "\"'”’)]}»」）】":
                end_pos += 1

            if is_cjk_end or end_pos == block_end or text[end_pos].isspace():
                trimmed = _trim_span(text, cur, end_pos)
                if trimmed is not None:
                    sentences.append(trimmed)
                cur = end_pos
                i = end_pos
                continue
        i += 1

    if cur < block_end:
        trimmed = _trim_span(text, cur, block_end)
        if trimmed is not None:
            sentences.append(trimmed)
    return sentences


def _enforce_link_and_emphasis_bounds(
    text: str,
    s: int,
    e: int,
    seg_bounds: Interval,
    links: Sequence[Interval],
    emphasis: Sequence[Interval],
) -> Interval | None:
    """Expand [s, e) if needed so it never splits a link or clips a short emphasized phrase."""
    seg_s, seg_e = seg_bounds
    changed = True
    while changed:
        changed = False
        for ls, le in links:
            if intervals_overlap((s, e), (ls, le)):
                ns = min(s, ls)
                ne = max(e, le)
                if ns < seg_s or ne > seg_e:
                    return None
                if ns != s or ne != e:
                    s, e = ns, ne
                    changed = True
        for es, ee in emphasis:
            if intervals_overlap((s, e), (es, ee)):
                ov = min(e, ee) - max(s, es)
                elen = ee - es
                if elen > 0 and (ov / elen >= 0.35 or (s > es and s < ee) or (e > es and e < ee)):
                    emp_txt = text[es:ee].strip()
                    # Never expand into a standalone trailing-colon header.
                    if not emp_txt.endswith((":", "：")) and count_units(emp_txt) <= 16:
                        ns = min(s, es)
                        ne = max(e, ee)
                        if ns >= seg_s and ne <= seg_e and (ns != s or ne != e):
                            s, e = ns, ne
                            changed = True
    trimmed = _trim_span(text, s, e)
    if trimmed is None:
        return None
    s, e = trimmed
    if s < seg_s or e > seg_e:
        return None
    return (s, e)


def _subclause_preserves_meaning(
    parent_text: str,
    sub_text: str,
    offset_in_parent: int,
    *,
    allow_outside_correction_if_kept: bool = False,
) -> bool:
    """Reject any sub-sentence slice that drops a condition, negation, or correction qualifier."""
    stripped = sub_text.strip()
    if not stripped or stripped.endswith((":", "：")):
        return False
    if not _balanced_enclosures(stripped):
        return False
    if _DANGLING_START_RE.match(stripped):
        return False

    prefix = parent_text[:offset_in_parent]
    suffix = parent_text[offset_in_parent + len(sub_text) :]
    outside = f"{prefix} {suffix}"

    # Never drop a restrictive condition (if/unless/falls/wenn/si/se/tranne/außer/場合のみ).
    if CONDITION_RE.search(outside):
        return False
    # Never drop a negation outside the sub-span.
    if NEGATION_RE.search(outside):
        return False
    # Never drop the sentence's correction/supersession cue.
    if CORRECTION_RE.search(outside):
        if not (allow_outside_correction_if_kept and CORRECTION_RE.search(stripped)):
            return False
    return True


def _generate_subclauses(
    text: str,
    sent_s: int,
    sent_e: int,
    seg_bounds: Interval,
    links: Sequence[Interval],
    emphasis: Sequence[Interval],
) -> list[Interval]:
    """Generate safe, meaning-preserving sub-sentence spans without breaking qualifiers or links."""
    sent_text = text[sent_s:sent_e]
    candidates: list[Interval] = []

    def try_add(
        rs: int,
        re_: int,
        *,
        allow_outside_corr: bool = False,
        min_u: int = 3,
    ) -> Interval | None:
        if rs >= re_:
            return None
        # Strip trailing comma/semicolon cleanly before validation.
        while re_ > rs and text[re_ - 1] in ",;，、 ":
            re_ -= 1
        fixed = _enforce_link_and_emphasis_bounds(text, rs, re_, seg_bounds, links, emphasis)
        if not fixed or fixed == (sent_s, sent_e):
            return None
        sub_t = text[fixed[0] : fixed[1]]
        if count_units(sub_t) < min_u:
            return None
        if _subclause_preserves_meaning(
            sent_text,
            sub_t,
            fixed[0] - sent_s,
            allow_outside_correction_if_kept=allow_outside_corr,
        ):
            candidates.append(fixed)
            return fixed
        return None

    # Track core range after optional lead-in stripping so subsequent clause rules compose cleanly.
    core_s, core_e = sent_s, sent_e

    # 1. Strip pure discourse / emoji / alert prefix (e.g., "🗓️ Action required: ", "ただし、", "Wichtige Terminänderung: ").
    m_lead = _DISCOURSE_LEADIN_RE.match(sent_text)
    if m_lead:
        sub_s = sent_s + m_lead.end()
        added = try_add(sub_s, sent_e, allow_outside_corr=True, min_u=3)
        if added is not None:
            core_s, core_e = added

    core_text = text[core_s:core_e]

    # 2. Split on semicolon or colon: emit right-hand clause (and left-hand ONLY if not a heading).
    for sep_match in re.finditer(r"([;；:])\s+", core_text):
        abs_sep = core_s + sep_match.start()
        if _index_inside_any(abs_sep, links):
            continue
        sep_ch = sep_match.group(1)
        # Right half after semicolon or colon.
        try_add(core_s + sep_match.end(), core_e, allow_outside_corr=(sep_ch == ":"), min_u=3)
        # Left half only for semicolon (never emit a colon header label).
        if sep_ch in (";", "；"):
            try_add(core_s, abs_sep, allow_outside_corr=False, min_u=3)

    # 3. Trim trailing causal/background clause ("... because our preflight archive still has...").
    m_causal = _CAUSAL_SEP_RE.search(core_text)
    if m_causal and m_causal.start() >= 10:
        try_add(core_s, core_s + m_causal.start(), allow_outside_corr=True, min_u=4)

    # 4. Trim trailing consequence clause (", otherwise the truck misses...") when left clause is
    #    already a complete action/deadline (never drops a leading condition!).
    m_cons = _CONSEQUENCE_SEP_RE.search(core_text)
    if m_cons and m_cons.start() >= 10:
        left_txt = core_text[: m_cons.start()]
        if _ACTION_OR_TIME_HINT_RE.search(left_txt) and not _LEADING_COND_START_RE.match(left_txt.strip()):
            try_add(core_s, core_s + m_cons.start(), allow_outside_corr=True, min_u=4)

    # 5. Self-contained leading conditional clause ("Unless you request X by Thursday 14 May at 16:00, ...").
    if _LEADING_COND_START_RE.match(core_text.strip()):
        # Find the first top-level comma (not inside a date like "Dienstag, 19. Mai") after >= 5 units.
        for cm in re.finditer(r",\s+", core_text):
            left_s = core_s
            left_e = core_s + cm.start()
            left_txt = text[left_s:left_e]
            if count_units(left_txt) >= 5 and _ACTION_OR_TIME_HINT_RE.search(left_txt):
                try_add(left_s, left_e, allow_outside_corr=False, min_u=5)
                break

    # 6. Concise target clause in a long supersession/reschedule sentence ("... von OLD auf NEW verschoben").
    if count_units(core_text) > 13 and CORRECTION_RE.search(core_text):
        for tm in _TARGET_CHANGE_RE.finditer(core_text):
            try_add(core_s + tm.start(), core_s + tm.end(), allow_outside_corr=True, min_u=4)

    # 7. Safe coordinate split on ", and " / ", und " / ", et " for long compound sentences (>15 units).
    if count_units(core_text) > 15:
        for cm in re.finditer(r",\s+(?:and|und|et|y)\s+", core_text, re.IGNORECASE):
            abs_c = core_s + cm.start()
            if _index_inside_any(abs_c, links):
                continue
            try_add(core_s, abs_c, allow_outside_corr=False, min_u=4)
            try_add(core_s + cm.end(), core_e, allow_outside_corr=False, min_u=4)

    # 8. Caller-provided emphasis spans inside the sentence (only if self-contained and not a colon header).
    for es, ee in emphasis:
        if sent_s <= es < ee <= sent_e and (es, ee) != (sent_s, sent_e):
            if not text[es:ee].strip().endswith((":", "：")):
                try_add(es, ee, allow_outside_corr=False, min_u=3)

    return candidates


def _emphasis_stats(span: Interval, emphasis: Sequence[Interval]) -> tuple[bool, float]:
    s, e = span
    span_len = max(1, e - s)
    ov_total = 0
    for es, ee in emphasis:
        if intervals_overlap((s, e), (es, ee)):
            ov_total += min(e, ee) - max(s, es)
    return (ov_total > 0, min(1.0, ov_total / span_len))


def generate_candidates(
    text: str,
    excluded: Sequence[Interval] = (),
    links: Sequence[Interval] = (),
    emphasis: Sequence[Interval] = (),
) -> list[CandidateSpan]:
    """Generate deduplicated, semantically safe candidate spans across the meaningful body."""
    if not text:
        return []

    active_segments = subtract_intervals(len(text), excluded)
    if not active_segments:
        return []

    all_links = merge_intervals(list(links) + detect_text_links(text))
    all_emphasis = merge_intervals(emphasis)

    para_records: list[tuple[Interval, int, bool, list[Interval]]] = []
    para_idx = 0
    total_sentences = 0

    for seg in active_segments:
        blocks = _split_paragraphs_in_segment(text, seg[0], seg[1])
        for bs, be, is_bullet in blocks:
            sents = _split_sentences_in_block(text, bs, be, all_links)
            if sents:
                para_records.append((seg, para_idx, is_bullet, sents))
                para_idx += 1
                total_sentences += len(sents)

    if total_sentences == 0:
        return []

    para_count = len(para_records)
    seen: set[Interval] = set()
    candidates: list[CandidateSpan] = []

    def add_candidate(
        raw_s: int,
        raw_e: int,
        seg_bounds: Interval,
        p_idx: int,
        s_global_idx: int,
        s_in_para: int,
        is_bullet: bool,
        is_subclause: bool,
        is_pair: bool,
        parent_bounds: Interval,
    ) -> None:
        fixed = _enforce_link_and_emphasis_bounds(text, raw_s, raw_e, seg_bounds, all_links, all_emphasis)
        if fixed is None or fixed in seen:
            return
        s, e = fixed
        for ex in excluded:
            if intervals_overlap((s, e), ex):
                return
        span_text = text[s:e]
        # Never emit a standalone heading/label ending in a colon.
        if span_text.rstrip().endswith((":", "：")):
            return
        u = count_units(span_text)
        if u <= 0:
            return
        seen.add((s, e))
        has_emp, emp_cov = _emphasis_stats((s, e), all_emphasis)
        has_lnk = any(intervals_overlap((s, e), lk) for lk in all_links)
        candidates.append(
            CandidateSpan(
                start=s,
                end=e,
                text=span_text,
                units=u,
                para_index=p_idx,
                para_count=para_count,
                sent_index=s_global_idx,
                sent_count=total_sentences,
                sent_in_para=s_in_para,
                is_bullet=is_bullet,
                is_subclause=is_subclause,
                is_pair=is_pair,
                has_emphasis=has_emp,
                emphasis_coverage=emp_cov,
                has_link=has_lnk,
                has_negation=bool(NEGATION_RE.search(span_text)),
                has_condition=bool(CONDITION_RE.search(span_text)),
                has_correction=bool(CORRECTION_RE.search(span_text)),
                parent_start=parent_bounds[0],
                parent_end=parent_bounds[1],
            )
        )

    global_sent_idx = 0
    for seg_bounds, p_idx, is_bullet, sents in para_records:
        for local_idx, (ss, se) in enumerate(sents):
            add_candidate(
                ss,
                se,
                seg_bounds,
                p_idx,
                global_sent_idx,
                local_idx,
                is_bullet,
                is_subclause=False,
                is_pair=False,
                parent_bounds=(ss, se),
            )

            for sub_s, sub_e in _generate_subclauses(text, ss, se, seg_bounds, all_links, all_emphasis):
                add_candidate(
                    sub_s,
                    sub_e,
                    seg_bounds,
                    p_idx,
                    global_sent_idx,
                    local_idx,
                    is_bullet,
                    is_subclause=True,
                    is_pair=False,
                    parent_bounds=(ss, se),
                )

            if local_idx + 1 < len(sents):
                ns, ne = sents[local_idx + 1]
                next_text = text[ns:ne]
                prev_text = text[ss:se]
                if (
                    _CONTINUATION_START_RE.match(next_text)
                    or CORRECTION_RE.search(next_text)
                    or (NEGATION_RE.search(prev_text) and CONDITION_RE.search(next_text))
                ):
                    pair_text = text[ss:ne]
                    if count_units(pair_text) <= 40:
                        add_candidate(
                            ss,
                            ne,
                            seg_bounds,
                            p_idx,
                            global_sent_idx,
                            local_idx,
                            is_bullet,
                            is_subclause=False,
                            is_pair=True,
                            parent_bounds=(ss, ne),
                        )

            global_sent_idx += 1

    return candidates
