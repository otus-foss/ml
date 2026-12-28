"""Convert validated synthetic rows without exposing labels to prediction."""


def convert(row):
    text = row["text"]
    positions = [0]
    for char in text:
        positions.append(positions[-1] + (2 if ord(char) > 65535 else 1))
    ranges = []
    previous = 0
    for label in row["spans"]:
        start, end = label["start"], label["end"]
        if not (previous <= start < end <= len(text) and text[start:end] == label["text"]):
            raise ValueError(row["id"])
        ranges.append([positions[start], positions[end]])
        previous = end
    record = dict(id=row["id"], text=text, lang=row["language"])
    if "excluded" in row:
        record["excluded"] = [[positions[a], positions[b]] for a, b in row["excluded"]]
    return record, ranges
