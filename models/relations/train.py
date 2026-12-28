"""Train on paired clauses. Gold spans are supervision for auditing, never inputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

DATA = Path(__file__).resolve().parents[2] / "datasets" / "relations"
sys.path.insert(0, str(DATA))
import logistics
import tasks as request_examples

LABELS = ["confirms", "replaces", "cancels", "completes", "reopens", "unrelated"]


def checked(rows):
    pairs = {}
    for row in rows:
        old, new, label = row["old"], row["new"], row["label"]
        if label not in LABELS or row["language"] not in {"en", "de", "fr", "it"}:
            raise ValueError("Invalid label or language")
        if old.count(row["old_span"]) != 1 or (
            new.count(row["new_span"]) != 1 if label != "unrelated" else bool(row["new_span"])
        ):
            raise ValueError("Ambiguous evidence")
        key = (old.casefold(), new.casefold())
        if key in pairs:
            raise ValueError("Duplicate clause pair")
        pairs[key] = row
    return list(pairs.values())


TOKEN = re.compile(r"\b(?:\d{1,2}:\d{2}|\w*\d\w*)\b")


def features(row):
    old, new = row["old"].casefold(), row["new"].casefold()
    values = set(TOKEN.findall(old))

    def kind(token):
        if ":" in token:
            return "time"
        return "ref" if any(c.isalpha() for c in token) else "num"

    def encode(match):
        token = match[0]
        return " " + kind(token) + ("same" if token in values else "other") + " "

    # Encode both directions. A changed identifier and a changed time have different meanings.
    later = set(TOKEN.findall(new))
    missing = sorted(kind(v) + "missing" for v in values - later)
    shared = sorted(kind(v) + "shared" for v in values & later)
    early_text = TOKEN.sub(lambda m: kind(m[0]), old)
    later_text = TOKEN.sub(encode, new)
    return " ".join(["early", early_text, "later", later_text, *missing, *shared])


def exported(path, x):
    with np.load(path, allow_pickle=False) as data:
        vector = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                 vocabulary=data["vocabulary"].tolist())
        vector.idf_ = data["idf"]
        logits = vector.transform(x) @ data["weights"].T + data["intercept"]
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (p / p.sum(axis=1, keepdims=True))[:, [data["labels"].tolist().index(k) for k in LABELS]]


def classifier():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(alpha=0.125, class_weight="balanced", max_iter=300),
    )


def evaluate(y, probabilities):
    predicted = np.array(LABELS)[probabilities.argmax(axis=1)]
    accepted = (probabilities.max(axis=1) >= 0.99) & (predicted == "replaces")
    return dict(labels=LABELS, confusion=confusion_matrix(y, predicted, labels=LABELS).tolist(),
                accuracy=float(np.mean(predicted == y)), replacements=int(accepted.sum()),
                false_replacements=int((accepted & (y != "replaces")).sum()),
                true_replacements=int((y == "replaces").sum()))


def scores(model, x):
    return model.predict_proba(x)[:, [list(model.classes_).index(label) for label in LABELS]]


def main(output):
    rows = checked([*logistics.rows(), *request_examples.rows()])
    x = np.array(list(map(features, rows)))
    y = np.array([r["label"] for r in rows])
    groups = [r["family"] for r in rows]
    probabilities = np.empty((len(rows), len(LABELS)))
    for fit, test in LeaveOneGroupOut().split(x, y, groups):
        probabilities[test] = scores(classifier().fit(x[fit], y[fit]), x[test])
    model = classifier().fit(x, y)
    vector, head = model.steps[0][1], model.steps[1][1]
    output.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(output / "model.npz", vocabulary=vector.get_feature_names_out().astype(str),
                        idf=vector.idf_, weights=head.coef_, intercept=head.intercept_, labels=head.classes_)
    np.testing.assert_allclose(exported(output / "model.npz", x), scores(model, x), atol=1e-10)
    results = dict(families=Counter(groups), rows=len(rows), development=evaluate(y, probabilities),
                   sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())
    (output / "development.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
