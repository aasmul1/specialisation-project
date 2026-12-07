#!/usr/bin/env python3
"""Train CARGO / TONNAGE classifiers on the cleaned set and score them against the LLM labels.

    python scripts/train_clean_classifier.py                          # all models, main split
    python scripts/train_clean_classifier.py --split-column split_random --models lr --run clf-random
    python scripts/train_clean_classifier.py --models lr --max-train 10000 --run clf-n10k

Models (--models, comma-separated):
  lr    TF-IDF word 1-2-grams + char 3-5-grams, logistic regression (C picked on val)
  svm   the same features, linear SVM
  xgb   XGBoost on TF-IDF word 1-2-grams + message shape (length, lines, digits, capitals),
        early stopping on val
The "label" is the LLM's category, so every score is agreement with the LLM, not accuracy
against the truth. Texts are cut to --max-chars before featurising.

Reads <data>/clean/messages.parquet and splits.parquet (clean_splits.py). Writes to
<data>/models/<run>/: the fitted features and models (joblib), predictions.parquet
(id, eval_set, model, score, pred; score = P(CARGO) for lr/xgb, the SVM margin for svm)
and metrics.json. Prints counts and scores only.
Run in a CPU job: bash idun/data_job.sh 04:00:00 16 128G
"""
import argparse, json, os, pathlib, time

import duckdb
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.svm import LinearSVC

from profile_raw import DATA, lit

CLASSES = ["CARGO", "TONNAGE"]          # p_cargo = probability of the first
EVAL_SETS = ("val", "test", "test_time")
VOCAB_SAMPLE = 100_000                  # vocabularies and idf are learnt on this many train texts


def log(msg, t0=[time.time()]):
    print(f"[{(time.time() - t0[0]) / 60:5.1f} min] {msg}", flush=True)


def shape_features(texts):
    """Per message: log length, lines, share of digits, share of capitals among letters."""
    out = np.empty((len(texts), 4), dtype=np.float32)
    for i, t in enumerate(texts):
        letters = sum(ch.isalpha() for ch in t) or 1
        out[i] = (np.log1p(len(t)), np.log1p(t.count("\n") + 1),
                  sum(ch.isdigit() for ch in t) / max(len(t), 1), sum(ch.isupper() for ch in t) / letters)
    return out


SHAPE_NAMES = ["shape:log_chars", "shape:log_lines", "shape:digit_share", "shape:capital_share"]


def vectorizers(word_features, char_features):
    common = dict(sublinear_tf=True, dtype=np.float32, min_df=5)
    return {"word": TfidfVectorizer(ngram_range=(1, 2), max_features=word_features, **common),
            "char": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=char_features, **common)}


def transform(vec, texts, jobs, chunk=20_000):
    """vec.transform in parallel chunks: the analyzers are pure Python and single-threaded."""
    parts = Parallel(n_jobs=jobs)(delayed(vec.transform)(texts[i:i + chunk]) for i in range(0, len(texts), chunk))
    return sparse.vstack(parts).tocsr()


def scores(y, p, threshold=0.5):
    """y: 1 = CARGO; p: score of CARGO, predicted CARGO when p >= threshold."""
    pred = (p >= threshold).astype(int)
    prec, rec, f1, n = precision_recall_fscore_support(y, pred, labels=[1, 0], zero_division=0)
    return {"n": int(len(y)), "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "roc_auc": roc_auc_score(y, p) if len(set(y)) == 2 else None,
            "per_class": {c: {"precision": prec[i], "recall": rec[i], "f1": f1[i], "n": int(n[i])}
                          for i, c in enumerate(CLASSES)},
            "confusion (rows = LLM label CARGO/TONNAGE, cols = predicted)":
                confusion_matrix(y, pred, labels=[1, 0]).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--run", default="clf-main", help="folder name under <data>/models/")
    ap.add_argument("--models", default="lr,svm,xgb")
    ap.add_argument("--split-column", default="split", choices=["split", "split_random"])
    ap.add_argument("--max-train", type=int, default=0, help="train on this many messages (0 = all)")
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--word-features", type=int, default=300_000)
    ap.add_argument("--char-features", type=int, default=300_000)
    ap.add_argument("--xgb-word-features", type=int, default=50_000)
    a = ap.parse_args()
    models = a.models.split(",")
    jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    os.umask(0o007)                                  # new files: project group only
    out = a.data / "models" / a.run
    out.mkdir(parents=True, exist_ok=True)

    clean, splits = a.data / "clean" / "messages.parquet", a.data / "clean" / "splits.parquet"
    df = duckdb.execute(f"""
        SELECT m.id, m.category, m.department, m.medium, m.text, s.{a.split_column} AS split, s.domain_seen,
               strftime(try_cast(m.created_at AS TIMESTAMP), '%Y-%m') AS month
        FROM read_parquet({lit(clean)}) m JOIN read_parquet({lit(splits)}) s USING (id)""").df()
    df["text"] = df.text.str.slice(0, a.max_chars)
    if a.split_column != "split":                    # domain_seen describes the grouped test set only
        df["domain_seen"] = pd.NA
    df["y"] = (df.category == "CARGO").astype(int)
    train = df[df.split == "train"]
    if a.max_train and a.max_train < len(train):     # stratified, the same rows every time
        frac = a.max_train / len(train)
        train = train.groupby("category").sample(frac=frac, random_state=0)
    sets = {s: df[df.split == s] for s in EVAL_SETS}
    log(f"train {len(train):,} | " + " | ".join(f"{s} {len(d):,}" for s, d in sets.items())
        + f" | {jobs} CPUs, split column {a.split_column}")

    vec = vectorizers(a.word_features, a.char_features)
    fit_on = train.text.sample(n=min(VOCAB_SAMPLE, len(train)), random_state=0).tolist()
    for name, v in vec.items():
        v.fit(fit_on)
        log(f"{name} vocabulary: {len(v.vocabulary_):,} features")
    X = {}
    for part, d in [("train", train), *sets.items()]:
        texts = d.text.tolist()
        X[part] = {name: transform(v, texts, jobs) for name, v in vec.items()}
        X[part]["shape"] = sparse.csr_matrix(np.vstack(Parallel(n_jobs=jobs)(
            delayed(shape_features)(texts[i:i + 20_000]) for i in range(0, len(texts), 20_000))))
        log(f"features for {part}")
    joblib.dump({"vectorizers": vec, "shape_names": SHAPE_NAMES, "max_chars": a.max_chars}, out / "features.joblib")

    y = {"train": train.y.to_numpy(), **{s: d.y.to_numpy() for s, d in sets.items()}}
    lin = {p: sparse.hstack([X[p]["word"], X[p]["char"]]).tocsr() for p in X}
    preds, metrics = [], {"run": a.run, "split_column": a.split_column, "n_train": len(train),
                          "max_chars": a.max_chars, "models": {}}
    always = {s: scores(y[s], np.zeros(len(y[s]))) for s in EVAL_SETS}   # "always TONNAGE"
    metrics["models"]["always TONNAGE (reference)"] = {"eval": always}

    def evaluate(name, score_of, threshold=0.5):
        """Scores on every eval set, and on test broken down by company seen / department / medium."""
        p = {s: score_of(s) for s in EVAL_SETS}
        res = {s: scores(y[s], p[s], threshold) for s in EVAL_SETS}
        for s, d in sets.items():
            preds.append(pd.DataFrame({"id": d.id.to_numpy(), "eval_set": s, "model": name, "score": p[s],
                                       "pred": np.where(p[s] >= threshold, "CARGO", "TONNAGE")}))

        def by(s, col, min_n=50):
            d = sets[s]
            return {str(k): scores(y[s][m], p[s][m], threshold) for k in d[col].dropna().unique()
                    if (m := d[col].eq(k).fillna(False).to_numpy(dtype=bool)).sum() >= min_n}

        res["test by domain_seen"] = by("test", "domain_seen", 1)
        res["test by department"] = by("test", "department")
        res["test by medium"] = by("test", "medium")
        res["test_time by month"] = by("test_time", "month")
        metrics["models"].setdefault(name, {})["eval"] = res
        log(f"{name}: " + "  ".join(f"{s} acc {res[s]['accuracy']:.4f} F1 {res[s]['macro_f1']:.4f}" for s in EVAL_SETS))
        # after every model, so a job that hits its time limit keeps the finished ones
        duckdb.from_df(pd.concat(preds, ignore_index=True)).write_parquet(str(out / "predictions.parquet"))
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))

    if "lr" in models:
        best = None
        for C in (1, 4, 16):
            m = LogisticRegression(C=C, solver="liblinear", max_iter=2000).fit(lin["train"], y["train"])
            f1 = f1_score(y["val"], m.predict(lin["val"]), average="macro")
            log(f"lr C={C}: val macro-F1 {f1:.4f}")
            if best is None or f1 > best[0]:
                best = (f1, C, m)
        lr = best[2]
        joblib.dump(lr, out / "lr.joblib")
        metrics["models"]["lr"] = {"C": best[1]}
        evaluate("lr", lambda s: lr.predict_proba(lin[s])[:, 1])

    if "svm" in models:
        svm = LinearSVC(C=0.5).fit(lin["train"], y["train"])
        joblib.dump(svm, out / "svm.joblib")
        evaluate("svm", lambda s: svm.decision_function(lin[s]), threshold=0)   # margin, not a probability

    if "xgb" in models:
        import xgboost as xgb
        # word features only (the most frequent), plus the 4 shape features
        keep = np.argsort(-np.asarray((X["train"]["word"] > 0).sum(axis=0)).ravel())[:a.xgb_word_features]
        word_names = vec["word"].get_feature_names_out()[keep]
        xg = {p: sparse.hstack([X[p]["word"][:, keep], X[p]["shape"]]).tocsr() for p in X}
        model = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.1, max_depth=8, subsample=0.8,
                                  colsample_bytree=0.5, tree_method="hist", n_jobs=jobs, eval_metric="logloss",
                                  early_stopping_rounds=50)
        model.fit(xg["train"], y["train"], eval_set=[(xg["val"], y["val"])], verbose=200)
        joblib.dump({"model": model, "feature_names": [*word_names, *SHAPE_NAMES], "word_columns": keep},
                    out / "xgb.joblib")
        metrics["models"]["xgb"] = {"best_iteration": int(model.best_iteration)}
        evaluate("xgb", lambda s: model.predict_proba(xg[s])[:, 1])

    print(f"\n== {a.run}: agreement with the LLM label (macro-F1 / accuracy)   train {len(train):,} messages")
    print(f"  {'model':<28}" + "".join(f"{s:>20}" for s in EVAL_SETS)
          + f"{'test, company seen':>22}{'test, company new':>20}")
    for name, m in metrics["models"].items():
        e = m["eval"]
        cells = [f"{e[s]['macro_f1']:.4f} / {e[s]['accuracy']:.4f}" for s in EVAL_SETS]
        by = e.get("test by domain_seen", {})
        cells += [f"{by[k]['macro_f1']:.4f}" if k in by else "-" for k in ("True", "False")]
        print(f"  {name:<28}" + "".join(f"{c:>20}" for c in cells[:3]) + f"{cells[3]:>22}{cells[4]:>20}")
    print(f"\nwrote {out}/ (features.joblib, <model>.joblib, predictions.parquet, metrics.json)")


if __name__ == "__main__":
    main()
