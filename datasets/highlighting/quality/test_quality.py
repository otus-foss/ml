import json
import random
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

from audit import cues, split, swaps
from check import check
from overlap import deduplicate, near_pairs
from publish import publish
from records import HERE, LANGS, SOURCES, body_units, count_units, parse, pinned, sha


def record(key="orders", lang="en", status="active", index=0):
    phrase = "Send the map"
    text = "📬 " + (key+" ")*152 + lang + ". " + phrase + "."
    start = text.index(phrase)
    span = dict(start=start, end=start+len(phrase), text=phrase)
    return dict(id=f"{key}-{lang}-{index}", family_id=key+"-a", language=lang, split="train",
                text=text, candidates=[dict(span, status=status)], spans=[span] if status=="active" else [])


def load(row, line=1):
    return parse(json.dumps(row).encode(), row["id"].split("-")[0], line)


def sample(key, lang, active):
    row = record(key, lang, "active" if active else "withdrawn", int(active))
    row["text"] += " " + ("current" if active else "past")
    return row


def shard(data, key):
    folder = data/key
    folder.mkdir()
    content = b"".join(json.dumps(sample(key, lang, active)).encode()+b"\n"
                       for lang in LANGS for active in (True, False))
    (folder/"data.jsonl").write_bytes(content)
    (folder/"READY").write_text(sha(content)+"  data.jsonl\n")
    return folder


class Validation(unittest.TestCase):
    def test_vendor_count_parity(self):
        for text in ("hello world", "L’avion de Saint-Étienne à 09:42", "übermorgen 9.15", "perché?",
                     "a\u0301\n📬", "https://example.invalid/a?b=c test", "字片あ", "x@example.invalid"):
            self.assertEqual(body_units(text), count_units(text))

    def test_code_points_and_boolean(self):
        self.assertGreater(load(record()).units, 150)
        for value in (True, 0, -1, 100000):
            row = record()
            row["candidates"][0]["start"] = value
            with self.assertRaises(ValueError):
                load(row)

    def test_grapheme(self):
        row = record()
        at = row["spans"][0]["end"]
        row["text"] = row["text"][:at] + "\u0301" + row["text"][at:]
        with self.assertRaisesRegex(ValueError, "grapheme"):
            load(row)

    def test_labels(self):
        for change in (dict(language="es"), dict(split="dev"), dict(spans=[]), dict(html=""),
                       dict(candidates=[]), dict(family_id="other-x"), dict(id="other-x"),
                       dict(excluded=[[0, len(record()["text"])]])):
            with self.assertRaises(ValueError):
                parse(json.dumps(record() | change).encode(), "orders", 1)
        row = record(status="invalid")
        with self.assertRaises(ValueError):
            load(row)
        row = record()
        row["candidates"] *= 2
        with self.assertRaises(ValueError):
            load(row)

    def test_duplicate_key(self):
        with self.assertRaisesRegex(ValueError, "repeated"):
            parse(b'{"a":true,"a":false}', "orders", 1)

    def test_empty_candidates(self):
        row = record(status="irrelevant")
        row["candidates"] = []
        self.assertFalse(load(row).actionable)

    def test_swaps(self):
        rows = []
        for i in range(2):
            row = record(index=i)
            row["text"] += " Return the key."
            start = row["text"].index("Return")
            row["candidates"].append(dict(start=start, end=start+14, text="Return the key"))
            for j,c in enumerate(row["candidates"]):
                c["status"] = "active" if i == j else "completed"
            row["spans"] = [row["candidates"][i]]
            rows.append(load(row))
        self.assertEqual(swaps(rows)["completed"], 1)
        self.assertEqual(cues(rows)["groups"]["phrase"]["mixed_groups"], 2)


class Isolation(unittest.TestCase):
    def test_quarantine(self):
        for reason, row in (("duplicate_id", record()), ("conflicting_annotations", record(status="completed",index=1)),
                            ("equivalent_copy", record(index=1))):
            rejected = {}
            keep, _ = deduplicate([load(record()), load(row,2)], rejected)
            self.assertEqual(set(rejected.values()), {reason})
            self.assertEqual(len(keep), int(reason=="equivalent_copy"))

    def test_cross_generator_templates(self):
        for suffix, reason in [("", "cross_source_body"), (" 2026", "cross_source_words"),
                               (" extra", "cross_source_near")]:
            a = record()
            b = record() | dict(id="travel-1", family_id="travel-a")
            a["text"] += " 2025" if suffix==" 2026" else ""
            b["text"] += suffix
            rejected = {}
            keep, _ = deduplicate([load(a), load(b)], rejected)
            self.assertFalse(keep)
            self.assertEqual(set(rejected.values()), {reason})

    def test_context_copy(self):
        a = record()
        b = record() | dict(id="travel-1", family_id="travel-a")
        b["text"] = b["text"].replace("Send the map", "Move the van")
        for c in b["spans"] + b["candidates"]:
            c["text"] = "Move the van"
        rejected = {}
        keep, _ = deduplicate([load(a), load(b)], rejected)
        self.assertFalse(keep)
        self.assertEqual(set(rejected.values()), {"cross_source_context"})

    def test_gram_index_matches_exhaustive(self):
        rng = random.Random(42)
        rows = []
        for i in range(90):
            words = list(range(rng.randint(14,60)))
            words[rng.randrange(len(words))] = rng.randrange(90)
            rows.append(SimpleNamespace(key=i//30, words=tuple(words), line=i))
        grams = [set(zip(r.words, r.words[1:], r.words[2:], r.words[3:])) for r in rows]
        expected = {(i,j) for i,j in combinations(range(len(rows)),2)
                    if rows[i].key != rows[j].key and 4*len(grams[i]&grams[j]) >= 3*len(grams[i]|grams[j])}
        self.assertTrue(expected)
        self.assertEqual(expected, {(a.line,b.line) for a,b,_ in near_pairs(rows)})

    def test_fallback(self):
        items = [load(sample(k,lang,y)) for k in SOURCES for lang in LANGS for y in (True,False)
                 if (k,lang,y) != ("meetings","it",False)]
        roles, _ = split(items)
        self.assertEqual({r.key for r in roles["cal"]}, {"community"})
        with self.assertRaisesRegex(ValueError, "calibration"):
            split([r for r in items if r.actionable or r.key=="ambiguity"])


class Publication(unittest.TestCase):
    def test_tamper(self):
        with tempfile.TemporaryDirectory(dir=HERE) as work:
            root = Path(work)
            folder = shard(root, "orders")
            (folder/"data.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                pinned(folder)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                publish(root, root)
            self.assertFalse((root/"manifest.json").exists())

    def test_invalid_duplicate_quarantines_valid_copy(self):
        with tempfile.TemporaryDirectory(dir=HERE) as work:
            root = Path(work)
            for k in SOURCES:
                shard(root, k)
            folder = root/"orders"
            file = folder/"data.jsonl"
            duplicate = sample("orders", "en", True) | dict(spans=[])
            file.write_bytes(file.read_bytes() + json.dumps(duplicate).encode()+b"\n")
            (folder/"READY").write_text(sha(file.read_bytes()))
            digest = publish(root, root)
            check(root, root, digest)
            data = json.loads((root/"manifest.json").read_bytes())
            self.assertEqual((data["received"],data["accepted"],data["quarantined"]), (81,79,2))

    def test_full_round_trip(self):
        with tempfile.TemporaryDirectory(dir=HERE) as work:
            root = Path(work)
            for k in SOURCES:
                shard(root, k)
            digest = publish(root, root)
            check(root, root, digest)
            data = json.loads((root/"manifest.json").read_bytes())
            self.assertEqual([data["splits"][role]["rows"] for role in ("fit","cal","dev")], [56,8,16])
            with self.assertRaisesRegex(ValueError, "published"):
                publish(root, root)
            (root/"dev.jsonl").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "dev"):
                check(root, root, digest)


if __name__ == "__main__":
    unittest.main()
