import base64
import json
import sys


def encode(row):
    texts = [row["text"], *row.get("later", [])]
    return "\t".join(base64.b64encode(text.encode()).decode() for text in texts)


if __name__ == "__main__":
    for line in sys.stdin:
        print(encode(json.loads(line)))
