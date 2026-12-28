"""Detect excluded regions (quotes, signatures, disclaimers, boilerplate) without rewriting text.

All returned intervals are sorted, merged, half-open Python code-point ranges into the
original body string. Caller-supplied `excluded` intervals are always preserved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .utf16 import Interval, merge_intervals

# Attribution and quote separator patterns aligned with Otus Mail's PlainQuote.kt and QuoteHeader.kt,
# extended to cover additional European and CJK mail clients.
_ORIGINAL_SEP_RE = re.compile(
    r"^\s*-{2,}\s*(?:"
    r"Original Message|Forwarded message|Begin forwarded message|"
    r"Ursprüngliche Nachricht|Weitergeleitete Nachricht|Anfang der weitergeleiteten Nachricht|"
    r"Message d['’]origine|Message transféré|Début du message réexpédié|"
    r"Messaggio originale|Messaggio inoltrato|"
    r"Mensaje original|Mensaje reenviado|"
    r"Mensagem original|Mensagem encaminhada|"
    r"Oorspronkelijk bericht|Doorgestuurd bericht|"
    r"Исходное сообщение|Пересылаемое сообщение|"
    r"元のメッセージ|転送されたメッセージ|"
    r"原始邮件|转发的邮件"
    r")\s*-{0,}\s*:?\s*$",
    re.IGNORECASE,
)

_ATTRIBUTION_RE = re.compile(
    r"^(?:"
    r"On\s+.{4,240}?\s+wrote:|"
    r"Am\s+.{4,240}?\s+schrieb\s+.{1,120}:|"
    r"Le\s+(?=.*(?:\d{4}|\d{1,2}[:h.]\d\d)).{4,240}?\s+a\s+écrit\s?:|"
    r"Il\s+(?=.*(?:\d{4}|\d{1,2}[:h.]\d\d))(?:giorno\s+)?.{4,240}?\s+ha\s+scritto\s?:|"
    r"El\s+(?=.*(?:\d{4}|\d{1,2}[:h.]\d\d)).{4,240}?\s+escribi[oó]\s?:|"
    r"Em\s+(?=.*(?:\d{4}|\d{1,2}[:h.]\d\d)).{4,240}?\s+escreveu\s?:|"
    r"Op\s+(?=.*(?:\d{4}|\d{1,2}[:h.]\d\d)).{4,240}?\s+schreef\s+.{1,120}:|"
    r"[^<>:\n]{1,80}<[^<>\s@]+@[^<>\s]+>\s+wrote:|"
    r".{4,160}?\s*さんが書きました\s*[:：]|"
    r"在\s*.{4,160}?\s*写道\s*[:：]|"
    r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}.{0,80}?写道\s*[:：]"
    r")\s*$",
    re.IGNORECASE,
)

_HEADER_FIELD_RE = re.compile(
    r"^(From|Von|De|Da|Sent|Date|Gesendet|Datum|Envoyé|Inviato|Enviado|"
    r"To|An|À|A|Para|Cc|Subject|Betreff|Objet|Oggetto|Asunto|Assunto|"
    r"差出人|送信日時|宛先|件名|发件人|发送时间|收件人|主题)"
    r"[ \u00A0\u202F]*[:：]\s*(.*)$",
    re.IGNORECASE,
)

_FROM_FIELD_NAMES = frozenset({"from", "von", "de", "da", "差出人", "发件人"})
_SENT_FIELD_NAMES = frozenset({"sent", "gesendet", "envoyé", "inviato", "enviado", "送信日時", "发送时间"})
_DATE_FIELD_NAMES = frozenset({"date", "datum"})
_SUBJECT_FIELD_NAMES = frozenset({"subject", "betreff", "objet", "oggetto", "asunto", "assunto", "件名", "主题"})

_SIG_DELIMITER_RE = re.compile(r"^(?:--\s*|—\s*|___+\s*|---+\s*)$")

_MOBILE_FOOTER_RE = re.compile(
    r"^(?:"
    r"Sent from my\b.*|"
    r"Sent via\s+(?:Proton|Fastmail|Spark|Apple|Gmail|Mobile).*|"
    r"Get Outlook for\s+(?:iOS|Android).*|"
    r"Von meinem\s+\S+\s+gesendet.*|"
    r"Gesendet von\s+(?:meinem|Mail für).*|"
    r"Envoyé de mon\b.*|"
    r"Inviato da\b.*|"
    r"Enviado desde mi\b.*|"
    r"Enviado do meu\b.*|"
    r"Verstuurd vanaf mijn\b.*|"
    r"Отправлено с\b.*|"
    r"iPhoneから送信.*|"
    r"发自我的\s*iPhone.*"
    r")$",
    re.IGNORECASE,
)

_SIGNOFF_RE = re.compile(
    r"^(?:"
    r"(?:Best|Kind|Warm|Warmest|Many|With)\s+(?:regards|wishes|thanks)|"
    r"Regards|Sincerely|Cheers|Best|Thanks|Thank you|Thanks again|Talk soon|Take care|All the best|Yours truly|Yours sincerely|"
    r"Mit freundlichen Grüßen|Freundliche Grüße|Viele Grüße|Beste Grüße|Herzliche Grüße|Liebe Grüße|Schöne Grüße|Vielen Dank|LG|VG|MfG|"
    r"Cordialement|Bien cordialement|Très cordialement|Meilleures salutations|Bonne journée|Merci d'avance|Amitiés|"
    r"Cordiali saluti|Distinti saluti|Un caro saluto|A presto|Grazie mille|"
    r"Saludos|Un saludo|Saludos cordiales|Atentamente|Muchas gracias|"
    r"Atenciosamente|Abraços|Obrigado|Obrigada|"
    r"Met vriendelijke groet|Vriendelijke groeten|Groeten|"
    r"С уважением|Всего доброго|"
    r"(?:引き続き)?よろしくお願いいたします。?|(?:引き続き)?よろしくお願いします。?|(?:引き続き)?よろしくお願い申し上げます。?|敬具|"
    r"此致|敬礼|顺颂商祺|谢谢|감사합니다\.?"
    r")[,!.\s]*$",
    re.IGNORECASE,
)

_PS_RE = re.compile(r"^\s*(?:P\.?S\.?|N\.?B\.?|追伸|附言)\s*[:：]?", re.IGNORECASE)

_BOILERPLATE_RE = re.compile(
    r"(?:"
    r"\bunsubscribe\b|"
    r"\bmanage (?:your )?(?:email )?preferences\b|"
    r"\bupdate (?:your )?(?:subscription|email) preferences\b|"
    r"\bview (?:this )?(?:email |message )?in (?:your )?browser\b|"
    r"\byou are receiving this (?:email|message) because\b|"
    r"\bthis (?:is an )?automated (?:email|message|notification)\b|"
    r"\b(?:please )?do not reply (?:directly )?to this (?:email|message)\b|"
    r"\bthis email and any (?:files|attachments) transmitted with it are confidential\b|"
    r"\bconfidentiality notice\s*:|"
    r"\bintended solely for the use of the individual or entity\b|"
    r"\ball rights reserved\b|"
    r"©\s*(?:19|20)\d{2}|"
    r"\bprivacy policy\b.{0,30}\bterms (?:of (?:use|service)|and conditions)\b|"
    r"\bnewsletter abbestellen\b|"
    r"\bhier abmelden\b|"
    r"\bdiese e-mail (?:ist|enthält) vertraulich|"
    r"\bdies ist eine automatisch(?:e| generierte) (?:e-mail|nachricht)|"
    r"\bbitte antworten sie nicht auf diese (?:e-mail|nachricht)|"
    r"\bse désabonner\b|\bdésinscription\b|"
    r"\bce message (?:et ses pièces jointes )?(?:est|sont) confidentiel|"
    r"\bmerci de ne pas répondre à cet e-mail|"
    r"\bcancelar (?:la )?suscripción\b|\bdarse de baja\b|"
    r"\bannulla iscrizione\b|\bdisiscriviti\b|"
    r"\buitschrijven\b|"
    r"配信停止|メール配信の解除|このメールは送信専用|"
    r"退订|取消订阅|此邮件由系统自动发送|请勿直接回复"
    r")",
    re.IGNORECASE,
)

_SIG_CONTACT_LINE_RE = re.compile(
    r"(?:"
    r"(?:\+?\d[\d\s().-]{6,}\d)|"
    r"[\w.+-]+@[\w-]+\.[\w.-]+|"
    r"(?:https?://|www\.)\S+|"
    r"^(?:Tel|Phone|Mobile|Cell|Fax|Office|Direct|Web|LinkedIn|Twitter|GitHub|Pronouns|Ext|Adresse|Telefon|Mobil)\s*[:.]|"
    r"\b(?:Inc\.|LLC|Ltd\.|GmbH|AG|S\.A\.|B\.V\.|Corp\.|University|Engineering|Manager|Director|Engineer|Lead|Designer|Founder|CEO|CTO|VP|Professor|Dr\.)\b"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LineSpan:
    index: int
    start: int
    end: int
    raw: str
    stripped: str


def split_line_spans(text: str) -> list[LineSpan]:
    """Split text into lines while keeping exact code-point start/end offsets."""
    spans: list[LineSpan] = []
    pos = 0
    for idx, chunk in enumerate(text.splitlines(keepends=True)):
        end = pos + len(chunk)
        raw = chunk.rstrip("\r\n")
        spans.append(LineSpan(index=idx, start=pos, end=end, raw=raw, stripped=raw.strip()))
        pos = end
    if pos < len(text):
        raw = text[pos:]
        spans.append(LineSpan(index=len(spans), start=pos, end=len(text), raw=raw, stripped=raw.strip()))
    return spans


def _is_quoted_line(line: LineSpan) -> bool:
    return line.stripped.startswith(">")


def _opens_header_block(lines: Sequence[LineSpan], idx: int) -> bool:
    m0 = _HEADER_FIELD_RE.match(lines[idx].stripped)
    if not m0 or m0.group(1).lower() not in _FROM_FIELD_NAMES:
        return False
    seen: set[str] = set()
    non_blank = 0
    for j in range(idx, min(len(lines), idx + 10)):
        s = lines[j].stripped
        if not s:
            continue
        m = _HEADER_FIELD_RE.match(s)
        if not m:
            break
        seen.add(m.group(1).lower())
        non_blank += 1
        if non_blank >= 8:
            break
    has_sent = any(k in _SENT_FIELD_NAMES for k in seen)
    has_date_and_subj = any(k in _DATE_FIELD_NAMES for k in seen) and any(k in _SUBJECT_FIELD_NAMES for k in seen)
    return has_sent or has_date_and_subj


def _find_attribution_end(lines: Sequence[LineSpan], idx: int) -> int | None:
    """Return index of last line belonging to attribution header, or None."""
    s = lines[idx].stripped
    if not s:
        return None
    if _ORIGINAL_SEP_RE.match(s):
        return idx
    if len(s) <= 300 and _ATTRIBUTION_RE.match(s):
        return idx
    # Wrapped 2-line attribution (e.g., Apple Mail / Gmail).
    if idx + 1 < len(lines) and lines[idx + 1].stripped:
        joined = f"{s} {lines[idx + 1].stripped}"
        if len(joined) <= 300 and _ATTRIBUTION_RE.match(joined):
            return idx + 1
    if _opens_header_block(lines, idx):
        return idx
    return None


def _is_likely_sig_line(stripped: str) -> bool:
    if not stripped:
        return True
    if _PS_RE.match(stripped):
        return False
    if _MOBILE_FOOTER_RE.match(stripped) or _BOILERPLATE_RE.search(stripped):
        return True
    if _SIG_CONTACT_LINE_RE.search(stripped):
        return True
    # Short name/role/company/location line without sentence punctuation in the middle.
    words = stripped.split()
    if len(words) <= 8 and len(stripped) <= 68 and not stripped.endswith("?"):
        # Avoid swallowing short imperative action lines like "Please send the invoice by Friday."
        if stripped.endswith(".") and len(words) >= 5:
            return False
        return True
    return False


def detect_excluded_regions(
    text: str,
    caller_excluded: Sequence[Interval] = (),
) -> list[Interval]:
    """Detect quotes, signatures, and boilerplate and merge with caller-supplied exclusions."""
    if not text:
        return []
    n = len(text)
    excluded: list[Interval] = [
        (max(0, s), min(n, e)) for s, e in caller_excluded if e > s
    ]
    lines = split_line_spans(text)
    if not lines:
        return merge_intervals(excluded)

    # Identify caller-covered lines so we don't mistakenly treat a body as empty or misplace quotes.
    merged_caller = merge_intervals(excluded)

    def line_is_caller_excluded(ln: LineSpan) -> bool:
        for cs, ce in merged_caller:
            if cs <= ln.start and ce >= ln.end:
                return True
            if cs >= ln.end:
                break
        return False

    # 1. Detect quoted blocks and inline `>` lines.
    # Determine whether `>` lines are interspersed with unquoted replies.
    active_lines = [ln for ln in lines if not line_is_caller_excluded(ln)]
    quote_cutoff_line: int | None = None

    for i, ln in enumerate(lines):
        if line_is_caller_excluded(ln):
            continue
        attr_end = _find_attribution_end(lines, i)
        if attr_end is not None:
            # Check whether this is an inline reply (unquoted prose interleaved after `>` lines).
            after = [l for l in lines[attr_end + 1 :] if l.stripped and not line_is_caller_excluded(l)]
            has_gt = any(_is_quoted_line(l) for l in after)
            has_interleaved_reply = False
            if has_gt:
                seen_gt = False
                for l in after:
                    if _is_quoted_line(l):
                        seen_gt = True
                    elif seen_gt and not _MOBILE_FOOTER_RE.match(l.stripped) and not _BOILERPLATE_RE.search(l.stripped):
                        # Non-quoted line after a quoted line -> inline reply!
                        has_interleaved_reply = True
                        break
            if has_interleaved_reply:
                # Exclude only the attribution header lines; `>` lines are excluded individually below.
                excluded.append((lines[i].start, lines[attr_end].end))
            else:
                quote_cutoff_line = i
                excluded.append((lines[i].start, n))
                break

    # Exclude all `>` lines (and trailing `>` blocks) before any cutoff.
    limit_idx = quote_cutoff_line if quote_cutoff_line is not None else len(lines)
    for i in range(limit_idx):
        ln = lines[i]
        if not line_is_caller_excluded(ln) and _is_quoted_line(ln):
            excluded.append((ln.start, ln.end))

    # 2. Detect signatures, mobile footers, and boilerplate in the remaining non-quoted lines.
    # Build contiguous non-blank paragraph blocks from [0, limit_idx).
    # First check explicit signature delimiter (`-- ` / `---` / `___`) and mobile footers.
    for i in range(limit_idx):
        ln = lines[i]
        if line_is_caller_excluded(ln) or _is_quoted_line(ln):
            continue
        s = ln.stripped
        if not s:
            continue

        if _MOBILE_FOOTER_RE.match(s):
            # Mobile footer is either standalone or followed only by short sig/boilerplate lines.
            tail_end = ln.end
            j = i + 1
            while j < limit_idx and (not lines[j].stripped or _is_likely_sig_line(lines[j].stripped)):
                tail_end = lines[j].end
                j += 1
            excluded.append((ln.start, tail_end))
            continue

        if _SIG_DELIMITER_RE.match(s):
            # Only treat as signature if there is non-blank content before it and the tail is signature-like
            # or <= 10 non-blank lines (RFC 3676).
            has_before = any(
                lines[k].stripped and not _is_quoted_line(lines[k]) and not line_is_caller_excluded(lines[k])
                for k in range(i)
            )
            if has_before:
                tail_nonblank = [lines[k] for k in range(i + 1, limit_idx) if lines[k].stripped and not _is_quoted_line(lines[k])]
                if len(tail_nonblank) <= 10 and not any(_PS_RE.match(l.stripped) for l in tail_nonblank):
                    excluded.append((ln.start, lines[limit_idx - 1].end))
                    limit_idx = i
                    break

    # 3. Detect sign-off block near the end of the active body (preserve P.S. lines).
    active_before_limit = [
        i for i in range(limit_idx)
        if lines[i].stripped and not _is_quoted_line(lines[i]) and not line_is_caller_excluded(lines[i])
    ]
    if len(active_before_limit) >= 2:
        # Look for a sign-off in the last 9 non-blank lines, after at least 1 content line.
        search_start = max(1, len(active_before_limit) - 9)
        for pos in range(search_start, len(active_before_limit)):
            line_idx = active_before_limit[pos]
            if not _SIGNOFF_RE.match(lines[line_idx].stripped):
                continue
            # Check remaining lines up to limit_idx: exclude contiguous signature lines, stop at P.S.
            sig_end = lines[line_idx].end
            valid_sig = True
            sig_lines_after = 0
            for k in range(line_idx + 1, limit_idx):
                s = lines[k].stripped
                if not s:
                    continue
                if _PS_RE.match(s):
                    break
                if _is_likely_sig_line(s) and sig_lines_after < 8:
                    sig_end = lines[k].end
                    sig_lines_after += 1
                else:
                    valid_sig = False
                    break
            if valid_sig:
                excluded.append((lines[line_idx].start, sig_end))
                break

    # 4. Detect boilerplate / legal disclaimer / unsubscribe paragraphs.
    para_start: int | None = None
    para_lines: list[LineSpan] = []

    def flush_paragraph() -> None:
        nonlocal para_start, para_lines
        if not para_lines:
            return
        para_text = " ".join(l.stripped for l in para_lines)
        if _BOILERPLATE_RE.search(para_text):
            # If the paragraph is short or mostly boilerplate/footer (or at the very top/bottom), exclude it.
            # Guard against excluding a real body paragraph that merely mentions "privacy policy" in prose.
            strong_footer = bool(
                re.search(
                    r"(?:unsubscribe|manage (?:your )?(?:email )?preferences|view (?:this )?(?:email )?in (?:your )?browser|"
                    r"you are receiving this (?:email|message) because|do not reply (?:directly )?to this|"
                    r"automated (?:email|message|notification)|confidentiality notice|transmitted with it are confidential|"
                    r"all rights reserved|©\s*(?:19|20)\d{2}|newsletter abbestellen|hier abmelden|se désabonner|"
                    r"cancelar (?:la )?suscripción|annulla iscrizione|uitschrijven|配信停止|退订|取消订阅|"
                    r"diese e-mail (?:ist|enthält) vertraulich|ce message (?:et ses pièces jointes )?(?:est|sont) confidentiel)",
                    para_text,
                    re.IGNORECASE,
                )
            )
            if strong_footer:
                excluded.append((para_lines[0].start, para_lines[-1].end))
        para_start = None
        para_lines = []

    for i in range(limit_idx):
        ln = lines[i]
        if line_is_caller_excluded(ln) or _is_quoted_line(ln) or not ln.stripped:
            flush_paragraph()
            continue
        if para_start is None:
            para_start = ln.start
        para_lines.append(ln)
    flush_paragraph()

    return merge_intervals(excluded)
