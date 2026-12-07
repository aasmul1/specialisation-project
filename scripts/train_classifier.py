#!/usr/bin/env python3
"""Train a classifier that predicts a message's category (CARGO / TONNAGE /
TONNAGE_AND_CARGO) from its text, and report how well it does.

The labels are the ones already in the dataset. Scores are measured with
5-fold cross-validation, grouped by sender: a sender's messages are never in
both the training and the test part of a fold, so the model cannot score well
just by recognising who wrote the mail (signatures, phone numbers, ...).

    python scripts/train_classifier.py
    python scripts/train_classifier.py --data output/example_data_llm_annotated.tsv
    python scripts/train_classifier.py --split    # fixed test set shared with the LLM runs

Writes output/misclassified.csv - every message the best model got wrong.
"""
import argparse, csv, pathlib, re, sys
import numpy as np
from dataset import load, load_split, sender
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

ROOT = pathlib.Path(__file__).resolve().parent.parent
csv.field_size_limit(10**9)

for stream in (sys.stdout, sys.stderr):   # Windows consoles default to cp1252
    try:
        stream.reconfigure(encoding="utf-8")
    except AttributeError:
        pass


def tfidf():
    # words and word pairs, plus character 3-5-grams so "30000mt", "shinc" and
    # misspellings still share features with their clean forms
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                        sublinear_tf=True, max_features=200_000))


MODELS = {
    "always the biggest class": lambda: DummyClassifier(strategy="most_frequent"),
    "tf-idf + logistic regression": lambda: make_pipeline(
        tfidf(), LogisticRegression(C=10, max_iter=2000, class_weight="balanced")),
    "tf-idf + linear SVM": lambda: make_pipeline(
        tfidf(), LinearSVC(C=1, class_weight="balanced")),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "example_data_llm.tsv"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--split", action="store_true",
                    help="train on data/splits.csv train+val, score on its test rows")
    a = ap.parse_args()

    rows = load(a.data)
    if a.split:
        return score_on_test_split(rows)
    texts = [r["text"] for r in rows]
    y = np.array([r["category"] for r in rows])
    senders = [sender(r) for r in rows]
    labels = sorted(set(y))

    grouped = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=0)
    results = {}
    for name, make in MODELS.items():
        pred = cross_val_predict(make(), texts, y, groups=senders, cv=grouped)
        results[name] = pred
        print(f"{name:30s} accuracy {np.mean(pred == y):.3f}   "
              f"macro-F1 {f1_score(y, pred, average='macro'):.3f}")

    best = max(results, key=lambda n: f1_score(y, results[n], average="macro"))
    pred = results[best]
    print(f"\nbest: {best}\n")
    print(classification_report(y, pred, digits=3, zero_division=0))
    print("confusion matrix (rows = label in data, columns = predicted)")
    w = max(map(len, labels))
    print(" " * w + "  " + "  ".join(f"{l[:9]:>9s}" for l in labels))
    for l, line in zip(labels, confusion_matrix(y, pred, labels=labels)):
        print(f"{l:>{w}s}  " + "  ".join(f"{n:9d}" for n in line))

    # Same model with an ordinary random split. If this scores clearly higher,
    # part of the "skill" above would have been recognising senders.
    plain = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=0)
    leak = cross_val_predict(MODELS[best](), texts, y, cv=plain)
    print(f"\nrandom split instead of by sender: macro-F1 {f1_score(y, leak, average='macro'):.3f}")

    out = ROOT / "output" / "misclassified.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(["message_id", "label_in_data", "predicted", "from", "text"])
        for r, p in zip(rows, pred):
            if p != r["category"]:
                wr.writerow([r["id"].strip('"'), r["category"], p, r["created_by"],
                             re.sub(r"[\r\n]+", r"\\n", r["text"]).strip()[:2000]])
    print(f"{int(np.sum(pred != y))} misclassified -> output/{out.name}")


def score_on_test_split(rows):
    """Same model, scored on the exact test rows the LLM runs use."""
    split = load_split()
    train = [r for r in rows if split.get(r["id"]) in ("train", "val")]
    test = [r for r in rows if split.get(r["id"]) == "test"]
    model = MODELS["tf-idf + logistic regression"]()
    model.fit([r["text"] for r in train], [r["category"] for r in train])
    y = np.array([r["category"] for r in test])
    pred = model.predict([r["text"] for r in test])
    print(f"tf-idf + logistic regression on the {len(test)} test rows "
          f"(trained on {len(train)}): accuracy {np.mean(pred == y):.3f}   "
          f"macro-F1 {f1_score(y, pred, average='macro'):.3f}\n")
    print(classification_report(y, pred, digits=3, zero_division=0))


if __name__ == "__main__":
    main()
