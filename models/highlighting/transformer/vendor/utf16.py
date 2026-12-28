"""Exact UTF-16 <-> Python Unicode code-point offset mapping and grapheme-safe snapping.

Otus Mail (Kotlin/Android and Swift/iOS) addresses text in half-open UTF-16 code-unit
intervals [start, end). Python indexes strings by Unicode code points. Characters above
U+FFFF occupy 1 Python index but 2 UTF-16 code units (a surrogate pair).
"""

from __future__ import annotations

import unicodedata
from typing import Iterable, Sequence

Interval = tuple[int, int]

_COMBINING_CATEGORIES = frozenset({"Mn", "Mc", "Me"})
_ZWJ = "\u200D"
_KEYCAP = "\u20E3"


def _is_variation_selector(cp: int) -> bool:
    return (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF)


def _is_skin_tone(cp: int) -> bool:
    return 0x1F3FB <= cp <= 0x1F3FF


def _is_regional_indicator(cp: int) -> bool:
    return 0x1F1E6 <= cp <= 0x1F1FF


def _is_tag_char(cp: int) -> bool:
    return 0xE0020 <= cp <= 0xE007F


def _is_extending(ch: str) -> bool:
    cp = ord(ch)
    if ch == _KEYCAP:
        return True
    if _is_variation_selector(cp) or _is_skin_tone(cp) or _is_tag_char(cp):
        return True
    return unicodedata.category(ch) in _COMBINING_CATEGORIES


class Utf16Map:
    """Bidirectional offset mapper between Python code points and UTF-16 code units."""

    __slots__ = ("text", "cp_len", "u16_len", "_cp_to_u16", "_u16_to_cp_floor", "_u16_to_cp_ceil")

    def __init__(self, text: str) -> None:
        self.text = text
        self.cp_len = len(text)
        cp_to_u16 = [0] * (self.cp_len + 1)
        u16_to_cp_floor: list[int] = []
        u16_to_cp_ceil: list[int] = []

        u16 = 0
        for idx, ch in enumerate(text):
            cp_to_u16[idx] = u16
            if ord(ch) > 0xFFFF:
                # High surrogate maps to idx for both start and end boundaries;
                # low surrogate snaps start back to idx and end forward to idx + 1.
                u16_to_cp_floor.append(idx)
                u16_to_cp_ceil.append(idx)
                u16_to_cp_floor.append(idx)
                u16_to_cp_ceil.append(idx + 1)
                u16 += 2
            else:
                u16_to_cp_floor.append(idx)
                u16_to_cp_ceil.append(idx)
                u16 += 1

        cp_to_u16[self.cp_len] = u16
        u16_to_cp_floor.append(self.cp_len)
        u16_to_cp_ceil.append(self.cp_len)

        self.u16_len = u16
        self._cp_to_u16 = cp_to_u16
        self._u16_to_cp_floor = u16_to_cp_floor
        self._u16_to_cp_ceil = u16_to_cp_ceil

    def cp_to_u16(self, cp_idx: int) -> int:
        clamped = max(0, min(self.cp_len, cp_idx))
        return self._cp_to_u16[clamped]

    def u16_to_cp_start(self, u16_idx: int) -> int:
        clamped = max(0, min(self.u16_len, u16_idx))
        return self._u16_to_cp_floor[clamped]

    def u16_to_cp_end(self, u16_idx: int) -> int:
        clamped = max(0, min(self.u16_len, u16_idx))
        return self._u16_to_cp_ceil[clamped]

    def u16_range_to_cp(self, start_u16: int, end_u16: int) -> Interval | None:
        if end_u16 <= start_u16:
            return None
        s = self.u16_to_cp_start(start_u16)
        e = self.u16_to_cp_end(end_u16)
        if e <= s:
            return None
        return (s, e)

    def u16_ranges_to_cp(self, ranges: Sequence[Sequence[int]] | None) -> list[Interval]:
        if not ranges:
            return []
        out: list[Interval] = []
        for item in ranges:
            if len(item) < 2:
                continue
            conv = self.u16_range_to_cp(int(item[0]), int(item[1]))
            if conv is not None:
                out.append(conv)
        return merge_intervals(out)

    def cp_range_to_u16(self, start_cp: int, end_cp: int) -> list[int]:
        s_cp, e_cp = snap_grapheme_bounds(self.text, start_cp, end_cp)
        return [self.cp_to_u16(s_cp), self.cp_to_u16(e_cp)]


def snap_grapheme_bounds(text: str, start: int, end: int) -> Interval:
    """Expand [start, end) minimally so neither edge cuts inside a grapheme cluster."""
    n = len(text)
    s = max(0, min(n, start))
    e = max(s, min(n, end))
    if s == e:
        return (s, e)

    # Pull start backward across extending marks, ZWJ sequences, and second half of flag pairs.
    while s > 0:
        ch = text[s]
        prev = text[s - 1]
        if _is_extending(ch) or ch == _ZWJ or prev == _ZWJ:
            s -= 1
            continue
        if _is_regional_indicator(ord(ch)) and _is_regional_indicator(ord(prev)):
            # Count consecutive regional indicators before s; odd count means s is the 2nd of a pair.
            ri_run = 0
            k = s - 1
            while k >= 0 and _is_regional_indicator(ord(text[k])):
                ri_run += 1
                k -= 1
            if ri_run % 2 == 1:
                s -= 1
                continue
        break

    # Push end forward across trailing extending marks, ZWJ sequences, and second half of flag pairs.
    while e < n:
        ch = text[e]
        prev = text[e - 1]
        if _is_extending(ch) or ch == _ZWJ or prev == _ZWJ:
            e += 1
            continue
        if _is_regional_indicator(ord(ch)) and _is_regional_indicator(ord(prev)):
            ri_run = 0
            k = e - 1
            while k >= 0 and _is_regional_indicator(ord(text[k])):
                ri_run += 1
                k -= 1
            if ri_run % 2 == 1:
                e += 1
                continue
        break

    return (s, e)


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return sorted, merged, non-overlapping half-open intervals."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[Interval] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def subtract_intervals(total_len: int, excluded: Sequence[Interval]) -> list[Interval]:
    """Return non-excluded half-open intervals covering [0, total_len)."""
    if total_len <= 0:
        return []
    merged = merge_intervals((max(0, s), min(total_len, e)) for s, e in excluded)
    out: list[Interval] = []
    cursor = 0
    for s, e in merged:
        if s > cursor:
            out.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < total_len:
        out.append((cursor, total_len))
    return out


def intervals_overlap(a: Interval, b: Interval) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def verify_utf16_span(text: str, start_u16: int, end_u16: int) -> str:
    """Decode slice by exact UTF-16 code units; raises ValueError on invalid offsets."""
    raw = text.encode("utf-16-le")
    u16_total = len(raw) // 2
    if not (0 <= start_u16 < end_u16 <= u16_total):
        raise ValueError(f"Invalid UTF-16 span [{start_u16}, {end_u16}) for length {u16_total}")
    chunk = raw[2 * start_u16 : 2 * end_u16]
    return chunk.decode("utf-16-le")
