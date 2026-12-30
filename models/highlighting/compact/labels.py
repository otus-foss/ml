"""All offsets on the JVM count UTF-16 code units."""


def units(text):
    return len(text.encode("utf-16-le")) // 2


def labels(row):
    if "candidates" in row:
        return [[(c["start"], c["end"]) for c in row["candidates"] if c["status"] in states]
                for states in ({"active"}, {"completed", "withdrawn"})]

    def locate(quote):
        text = row["text"]
        if not quote or text.count(quote) != 1:
            raise ValueError("Expected one occurrence of a labeled phrase")
        start = units(text[:text.index(quote)])
        return start, start + units(quote)

    return [[locate(q) for q in row[key]] for key in ("gold", "stale")]


def matches(span, target):
    a, b = span
    c, d = target
    return 2 * (min(b, d) - max(a, c)) >= max(b - a, d - c)
