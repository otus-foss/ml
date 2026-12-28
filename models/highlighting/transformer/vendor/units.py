"""Multilingual meaningful-body unit counter and estimated reading-time calculator.

Contract unit definition (ML v1/CONTRACT.md):
- Count only non-excluded (meaningful) text.
- Count letter and digit words with internal hyphens or apostrophes as 1 unit each.
  URLs and email addresses count as 1 unit each so query strings do not inflate length.
- For continuous Han, kana (Hiragana/Katakana), Thai, Lao, Khmer, and Myanmar runs,
  count ceil(len(run) / 2) units (one unit per two continuous characters, rounded up).
- Budget ceiling is floor(units * density) with no minimum quota.

Alternative counters (script-weighted lexical units and estimated reading time in seconds)
are computed alongside the contract counter for comparative eligibility analysis.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

from .utf16 import Interval, subtract_intervals

# Match URLs and email addresses first so they count as 1 unit each.
_LINK_OR_EMAIL_RE = re.compile(
    r"(?:https?://[^\s<>\"']+|www\.[^\s<>\"']+|\b[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63})+)",
    re.IGNORECASE,
)

# Continuous no-space scripts (Han, Hiragana, Katakana, Thai, Lao, Khmer, Myanmar).
_CONTINUOUS_RUN_RE = re.compile(
    r"[\u3040-\u30FF\u31F0-\u31FF\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF"
    r"\uFF66-\uFF9F\u0E00-\u0EFF\u1000-\u109F\u1780-\u17FF\U00020000-\U0002EBEF]+"
)

# Letter/digit words with internal hyphens or apostrophes (excluding continuous scripts above).
_WORD_TOKEN_RE = re.compile(
    r"[0-9A-Za-z\u00C0-\u024F\u0370-\u03FF\u0400-\u052F\u0590-\u06FF\u0750-\u077F"
    r"\u0900-\u097F\u1100-\u11FF\uAC00-\uD7AF\u1E00-\u1EFF]+"
    r"(?:[-'’][0-9A-Za-z\u00C0-\u024F\u0370-\u03FF\u0400-\u052F\u0590-\u06FF"
    r"\u0900-\u097F\u1100-\u11FF\uAC00-\uD7AF\u1E00-\u1EFF]+)*"
)

HAN_CHARS_PER_UNIT = 1.8
KANA_CHARS_PER_UNIT = 2.5
SE_ASIAN_CHARS_PER_UNIT = 4.0

# Silent reading speeds in units/minute (Trauzettel-Klosinski & Dietz 2012; Brysbaert 2019).
# Proxy for comparative analysis, not measured user reading time.
READING_UNITS_PER_MIN: dict[str, float] = {
    "en": 238.0,
    "de": 179.0,
    "fr": 195.0,
    "es": 218.0,
    "it": 188.0,
    "pt": 181.0,
    "nl": 202.0,
    "pl": 166.0,
    "ru": 184.0,
    "uk": 184.0,
    "ar": 138.0,
    "he": 187.0,
    "tr": 166.0,
    "sv": 199.0,
    "fi": 161.0,
    "da": 195.0,
    "no": 195.0,
    "cs": 175.0,
    "ko": 190.0,
    "zh": 135.0,
    "ja": 178.0,
    "th": 175.0,
    "hi": 175.0,
}
DEFAULT_UNITS_PER_MIN = 200.0


def _is_han(cp: int) -> bool:
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2EBEF
    )


def _is_kana(cp: int) -> bool:
    return 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF or 0xFF66 <= cp <= 0xFF9F


def _is_se_asian_nospace(cp: int) -> bool:
    return 0x0E00 <= cp <= 0x0EFF or 0x1000 <= cp <= 0x109F or 0x1780 <= cp <= 0x17FF


def _is_arabic(cp: int) -> bool:
    return 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F


def _is_cyrillic(cp: int) -> bool:
    return 0x0400 <= cp <= 0x052F


def _is_hangul(cp: int) -> bool:
    return 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF


@dataclass(frozen=True)
class BodyMeasurement:
    units: int
    raw_units: int
    weighted_units: float
    meaningful_chars: int
    total_chars: int
    meaningful_ratio: float
    estimated_reading_sec: float
    effective_lang: str
    dominant_script: str
    word_tokens: int
    continuous_chars: int
    continuous_units: int
    link_tokens: int


def count_text_units_detailed(text: str) -> tuple[int, float, int, int, int, int, dict[str, int]]:
    """Count contract units, script-weighted units, and script breakdown for a text segment."""
    if not text:
        return 0, 0.0, 0, 0, 0, 0, {}

    link_count = 0

    def _replace_link(_m: re.Match[str]) -> str:
        nonlocal link_count
        link_count += 1
        return " "

    cleaned = _LINK_OR_EMAIL_RE.sub(_replace_link, text)

    continuous_chars = 0
    continuous_units = 0

    def _count_continuous(m: re.Match[str]) -> str:
        nonlocal continuous_chars, continuous_units
        run_len = len(m.group(0))
        continuous_chars += run_len
        continuous_units += (run_len + 1) // 2  # ceil(run_len / 2)
        return " "

    non_continuous = _CONTINUOUS_RUN_RE.sub(_count_continuous, cleaned)
    word_tokens = len(_WORD_TOKEN_RE.findall(non_continuous))
    contract_units = word_tokens + link_count + continuous_units

    han = 0
    kana = 0
    se_asian = 0
    scripts: dict[str, int] = {
        "latin": 0,
        "cyrillic": 0,
        "arabic": 0,
        "han": 0,
        "kana": 0,
        "hangul": 0,
        "se_asian": 0,
    }
    for ch in cleaned:
        cp = ord(ch)
        if _is_han(cp):
            han += 1
            scripts["han"] += 1
        elif _is_kana(cp):
            kana += 1
            scripts["kana"] += 1
        elif _is_se_asian_nospace(cp):
            se_asian += 1
            scripts["se_asian"] += 1
        elif _is_arabic(cp):
            scripts["arabic"] += 1
        elif _is_cyrillic(cp):
            scripts["cyrillic"] += 1
        elif _is_hangul(cp):
            scripts["hangul"] += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= cp <= 0x024F):
            scripts["latin"] += 1

    weighted_units = (
        float(word_tokens)
        + float(link_count)
        + (han / HAN_CHARS_PER_UNIT)
        + (kana / KANA_CHARS_PER_UNIT)
        + (se_asian / SE_ASIAN_CHARS_PER_UNIT)
    )
    return contract_units, weighted_units, word_tokens, continuous_chars, continuous_units, link_count, scripts


def count_units(text: str) -> int:
    """Return exact contract unit count for a text slice."""
    units, *_ = count_text_units_detailed(text)
    return units


def budget_cap(units: int, density: float) -> int:
    """Hard highlight unit ceiling: floor(units * density), no minimum quota."""
    if units <= 0 or density <= 0.0:
        return 0
    return int(math.floor(units * density + 1e-12))


def normalize_lang(lang: str | None) -> str:
    if not lang:
        return "und"
    base = lang.strip().lower().split("-")[0].split("_")[0]
    return base or "und"


def infer_script_and_rate(lang: str, scripts: dict[str, int]) -> tuple[str, float]:
    """Infer dominant script and reading rate proxy in units/min."""
    dominant = "latin"
    if scripts:
        if scripts.get("kana", 0) >= 3:
            dominant = "japanese"
        else:
            dominant = max(scripts.items(), key=lambda kv: kv[1])[0]
            if scripts.get(dominant, 0) == 0:
                dominant = "latin"

    base = normalize_lang(lang)
    if base != "und" and base in READING_UNITS_PER_MIN:
        return dominant, READING_UNITS_PER_MIN[base]

    script_rate = {
        "japanese": READING_UNITS_PER_MIN["ja"],
        "han": READING_UNITS_PER_MIN["zh"],
        "arabic": READING_UNITS_PER_MIN["ar"],
        "cyrillic": READING_UNITS_PER_MIN["ru"],
        "hangul": READING_UNITS_PER_MIN["ko"],
        "se_asian": READING_UNITS_PER_MIN["th"],
        "latin": DEFAULT_UNITS_PER_MIN,
    }.get(dominant, DEFAULT_UNITS_PER_MIN)
    return dominant, script_rate


def measure_body(
    text: str,
    excluded: Sequence[Interval] = (),
    lang: str = "und",
) -> BodyMeasurement:
    """Measure raw and meaningful body units plus reading-time proxy."""
    raw_units, *_ = count_text_units_detailed(text)
    active_intervals = subtract_intervals(len(text), excluded)

    active_units = 0
    weighted_total = 0.0
    word_total = 0
    cont_chars_total = 0
    cont_units_total = 0
    link_total = 0
    scripts_total: dict[str, int] = {}
    meaningful_chars = 0

    for s, e in active_intervals:
        seg = text[s:e]
        meaningful_chars += len(seg.strip())
        u, wu, wt, cc, cu, lk, sc = count_text_units_detailed(seg)
        active_units += u
        weighted_total += wu
        word_total += wt
        cont_chars_total += cc
        cont_units_total += cu
        link_total += lk
        for k, v in sc.items():
            scripts_total[k] = scripts_total.get(k, 0) + v

    base_lang = normalize_lang(lang)
    dominant, rate = infer_script_and_rate(base_lang, scripts_total)
    reading_sec = (active_units / rate) * 60.0 if rate > 0 else 0.0
    total_chars = len(text.strip())
    ratio = (meaningful_chars / total_chars) if total_chars > 0 else 0.0

    return BodyMeasurement(
        units=active_units,
        raw_units=raw_units,
        weighted_units=weighted_total,
        meaningful_chars=meaningful_chars,
        total_chars=total_chars,
        meaningful_ratio=ratio,
        estimated_reading_sec=reading_sec,
        effective_lang=base_lang,
        dominant_script=dominant,
        word_tokens=word_total,
        continuous_chars=cont_chars_total,
        continuous_units=cont_units_total,
        link_tokens=link_total,
    )
