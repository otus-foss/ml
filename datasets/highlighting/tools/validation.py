"""Validate the original text and its code point ranges without rewriting either."""

import re
from html.parser import HTMLParser


def scalar_text(value: object) -> bool:
    return isinstance(value, str) and not re.search(r"[\ud800-\udfff\x00]", value)


def check_spans(text: str, spans: object) -> list[str]:
    if not isinstance(spans, list):
        return ["spans must be an array"]
    encoded = text.encode("utf-16-le")
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
    if encoded.decode("utf-16-le") != text or offsets[-1] * 2 != len(encoded):
        return ["UTF-16 text round trip failed"]

    errors = []
    previous_end = 0
    for index, span in enumerate(spans):
        label = f"spans[{index}]"
        if not isinstance(span, dict):
            errors.append(f"{label} must be an object")
            continue
        start, end = span.get("start"), span.get("end")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
        ):
            errors.append(
                f"{label} needs integer bounds 0 <= start < end <= {len(text)}"
            )
            continue
        if start < previous_end:
            errors.append(f"{label} overlaps an earlier range or is out of order")
        previous_end = max(previous_end, end)
        if text[start:end] != span.get("text"):
            errors.append(f"{label} differs from text[{start}:{end}]")
        elif not span["text"].strip():
            errors.append(f"{label} contains only whitespace")
        left, right = offsets[start] * 2, offsets[end] * 2
        try:
            if (
                len(encoded[:left].decode("utf-16-le")) != start
                or len(encoded[:right].decode("utf-16-le")) != end
                or encoded[left:right].decode("utf-16-le") != text[start:end]
            ):
                errors.append(f"{label} UTF-16 range round trip failed")
        except UnicodeDecodeError:
            errors.append(f"{label} splits a UTF-16 surrogate pair")
    return errors


VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
BLOCK = {
    "address",
    "article",
    "aside",
    "blockquote",
    "br",
    "div",
    "dl",
    "dt",
    "dd",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "li",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "tbody",
    "td",
    "th",
    "thead",
    "tr",
    "ul",
}
INVISIBLE = {"head", "script", "style", "template", "title"}
HIDDEN_STYLE = re.compile(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b", re.IGNORECASE
)
TAG = re.compile(r"<!--|</?[a-zA-Z][\w:-]*(?:\s[^<>]*)?/?>")


class VisibleHTML(HTMLParser):
    """Read the balanced subset of HTML used by synthetic messages."""

    def __init__(self):
        super().__init__()
        self.stack = []
        self.parts = []
        self.errors = []

    @property
    def hidden(self):
        return bool(self.stack and self.stack[-1][1])

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if len(attributes) != len(attrs):
            self.errors.append(f"duplicate attribute on <{tag}>")
        hidden = (
            self.hidden
            or tag in INVISIBLE
            or "hidden" in attributes
            or bool(HIDDEN_STYLE.search(attributes.get("style") or ""))
        )
        if not hidden and tag in BLOCK:
            self.parts.append(" ")
        if tag not in VOID:
            self.stack.append((tag, hidden))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.errors.append(f"self-closing <{tag}> requires an end tag")
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1][0] != tag:
            self.errors.append(f"unexpected </{tag}>")
            return
        _, hidden = self.stack.pop()
        if not hidden and tag in BLOCK:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)

    def visible(self, source):
        self.feed(source)
        self.close()
        if self.stack:
            self.errors.append(f"unclosed <{self.stack[-1][0]}>")
        return " ".join("".join(self.parts).split())


def check_row(row: dict) -> list[str]:
    errors = []
    for key in ("id", "family_id", "language"):
        value = row.get(key)
        if not scalar_text(value) or not value.strip() or value.strip() != value:
            errors.append(f"{key} needs a nonempty string without outer whitespace")
    if isinstance(row.get("language"), str) and not re.fullmatch(
        r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*", row["language"]
    ):
        errors.append("invalid language tag")
    if row.get("split") not in ("train", "dev"):
        errors.append("split must be train or dev")
    text = row.get("text")
    if not scalar_text(text) or not text.strip():
        return [
            *errors,
            "text needs visible Unicode without NUL or unpaired surrogates",
        ]
    if TAG.search(text) or set("⟦⟧").intersection(text):
        errors.append("text contains markup")
    errors.extend(check_spans(text, row.get("spans")))
    if "html" in row:
        if not scalar_text(row["html"]):
            return [*errors, "html must be a Unicode string"]
        if set("⟦⟧").intersection(row["html"]):
            errors.append("html contains annotation markers")
        parser = VisibleHTML()
        try:
            visible = parser.visible(row["html"])
        except (AssertionError, ValueError):
            errors.append("invalid HTML syntax")
        else:
            errors.extend(parser.errors)
            if visible != " ".join(text.split()):
                errors.append(
                    "visible HTML differs from text after collapsing whitespace"
                )
    return errors
