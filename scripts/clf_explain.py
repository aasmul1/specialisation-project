"""Explain the CARGO / TONNAGE classifiers of train_clean_classifier.py. Used by
notebook/xai_classifier.ipynb; everything here reads real messages, so run it on IDUN only.

    feats, models, metrics, preds = load_run(DATA, "clf-main")
    X = linear_matrix(feats, texts)                       # word + char TF-IDF, as in training
    global_features(models["lr"].coef_[0], X, y, senders, linear_names(feats))
    att = char_attribution(text, X[i], coef, feats)       # contribution per character
    HTML(html_explained(text, att, "title"))

For logistic regression the contributions are exact: coefficient x TF-IDF value, > 0 pushes
towards CARGO. For XGBoost they are its built-in SHAP values (pred_contribs).
"""
import html, json, re
from collections import defaultdict

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from profile_raw import lit
from train_clean_classifier import shape_features, transform

TOKEN = re.compile(r"(?u)\b\w\w+\b")    # TfidfVectorizer's default token_pattern
CARGO_RGB, TONNAGE_RGB = (42, 120, 214), (235, 104, 52)


def load_run(data, run):
    """Fitted features, models, metrics.json and predictions joined with the messages."""
    d = data / "models" / run
    feats = joblib.load(d / "features.joblib")
    models = {m: joblib.load(d / f"{m}.joblib") for m in ("lr", "svm", "xgb") if (d / f"{m}.joblib").exists()}
    metrics = json.loads((d / "metrics.json").read_text())
    preds = duckdb.execute(f"""
        SELECT p.*, m.category, m.department, m.medium, m.sender, m.domain, m.n_chars, m.actions, m.text,
               s.domain_seen, strftime(try_cast(m.created_at AS TIMESTAMP), '%Y-%m') AS month
        FROM read_parquet({lit(d / 'predictions.parquet')}) p
        JOIN read_parquet({lit(data / 'clean' / 'messages.parquet')}) m USING (id)
        JOIN read_parquet({lit(data / 'clean' / 'splits.parquet')}) s USING (id)""").df()
    preds["agree"] = preds.pred == preds.category
    preds["y"] = (preds.category == "CARGO").astype(int)
    return feats, models, metrics, preds


def linear_matrix(feats, texts, jobs=4):
    """The word + char TF-IDF matrix the linear models were trained on."""
    v = feats["vectorizers"]
    texts = [t[:feats["max_chars"]] for t in texts]
    return sparse.hstack([transform(v["word"], texts, jobs), transform(v["char"], texts, jobs)]).tocsr()


def linear_names(feats):
    v = feats["vectorizers"]
    return np.array([*(f"w:{n}" for n in v["word"].get_feature_names_out()),
                     *(f"c:{n}" for n in v["char"].get_feature_names_out())], dtype=object)


def global_features(coef, X, y, senders, names, top=30):
    """Features ranked by their mean contribution over the messages of each class.

    A large coefficient on a feature that almost never occurs matters little, so the ranking
    is by coefficient x TF-IDF averaged over the class's messages. `senders` = how many
    different senders' messages contain the feature: a top feature used by only a handful
    of senders is a template or signature, not language."""
    C = (X @ sparse.diags(coef)).tocsr()
    Xc = X.tocsc()
    senders = np.asarray(senders, dtype=object)
    tables = {}
    for label, mask, sign in (("CARGO", y == 1, 1), ("TONNAGE", y == 0, -1)):
        mean = sign * np.asarray(C[mask].sum(axis=0)).ravel() / max(mask.sum(), 1)
        idx = np.argsort(-mean)[:top]
        rows = []
        for j in idx:
            r = Xc[:, j].nonzero()[0]
            rows.append({"feature": names[j], "mean contribution": mean[j], "coefficient": coef[j],
                         "% of CARGO": 100 * np.isin(r, np.flatnonzero(y == 1)).sum() / max((y == 1).sum(), 1),
                         "% of TONNAGE": 100 * np.isin(r, np.flatnonzero(y == 0)).sum() / max((y == 0).sum(), 1),
                         "senders": len(set(senders[r]) - {None})})
        tables[label] = pd.DataFrame(rows)
    return tables


def char_attribution(text, xrow, coef, feats):
    """Contribution of every character of text: each word / char n-gram feature's
    coefficient x TF-IDF value, split over its occurrences and spread over their characters."""
    v = feats["vectorizers"]
    n_word = len(v["word"].vocabulary_)
    t = text[:feats["max_chars"]]
    low = "".join(c.lower()[:1] or c for c in t)      # lowercase, keeping every position
    vals = dict(zip(xrow.indices, xrow.data))
    occ = defaultdict(list)
    toks = [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(low)]
    grams = [(w, s, e) for w, s, e in toks]                                     # unigrams
    grams += [(a[0] + " " + b[0], a[1], b[2]) for a, b in zip(toks, toks[1:])]  # bigrams
    for gram, s, e in grams:
        j = v["word"].vocabulary_.get(gram)
        if j is not None and j in vals:
            occ[j].append((s, e))
    for m in re.finditer(r"\S+", low):                # char_wb: n-grams of " word "
        padded, base = " " + m.group() + " ", m.start() - 1
        for n in range(3, 6):
            for i in range(len(padded) - n + 1):
                j = v["char"].vocabulary_.get(padded[i:i + n])
                if j is not None and n_word + j in vals:
                    occ[n_word + j].append((max(base + i, m.start()), min(base + i + n, m.end())))
    att = np.zeros(len(t))
    for j, spans in occ.items():
        share = coef[j] * vals[j] / len(spans)
        for s, e in spans:
            att[s:e] += share / max(e - s, 1)
    return att


def html_explained(text, att, title="", cap=None):
    """text with each character's background coloured by its contribution: blue = CARGO, orange = TONNAGE."""
    t = text[:len(att)]
    if cap is None:                                   # full colour from the 98th percentile up
        cap = float(np.quantile(np.abs(att[att != 0]), 0.98)) if np.any(att) else 1.0
    out, prev, buf = [], None, []

    def flush():
        if buf:
            s = html.escape("".join(buf))
            out.append(f'<span style="background:{prev}">{s}</span>' if prev else s)

    for ch, a in zip(t, att):
        alpha = round(min(abs(a) / cap, 1) * 0.8, 1) if cap else 0
        rgb = CARGO_RGB if a > 0 else TONNAGE_RGB
        style = f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha})" if alpha else None
        if style != prev:
            flush()
            prev, buf = style, []
        buf.append(ch)
    flush()
    more = f" [... {len(text) - len(t):,} more characters not used by the model]" if len(text) > len(t) else ""
    return (f'<div style="background:#fcfcfb;color:#0b0b0b;border:1px solid #e1e0d9;border-radius:6px;'
            f'padding:8px 10px;margin:6px 0;font-family:ui-monospace,Consolas,monospace;font-size:12px">'
            f'<div style="font-family:sans-serif;font-weight:600;margin-bottom:4px">{html.escape(title)}</div>'
            f'<div style="white-space:pre-wrap;word-break:break-word">{"".join(out)}{html.escape(more)}</div></div>')


def xgb_matrix(feats, xg, texts, jobs=4):
    """The XGBoost input: the kept word TF-IDF columns + the 4 shape features."""
    texts = [t[:feats["max_chars"]] for t in texts]
    w = transform(feats["vectorizers"]["word"], texts, jobs)[:, xg["word_columns"]]
    return sparse.hstack([w, sparse.csr_matrix(shape_features(texts))]).tocsr()


def xgb_shap(xg, X):
    """SHAP value per message and feature (n x features), > 0 pushes towards CARGO."""
    import xgboost
    model = xg["model"]
    contrib = model.get_booster().predict(xgboost.DMatrix(X), pred_contribs=True,
                                          iteration_range=(0, model.best_iteration + 1))
    return contrib[:, :-1]                            # last column is the bias


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes of n."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    d = 1 + z ** 2 / np.maximum(n, 1)
    c = (p + z ** 2 / (2 * np.maximum(n, 1))) / d
    h = z * np.sqrt(p * (1 - p) / np.maximum(n, 1) + z ** 2 / (4 * np.maximum(n, 1) ** 2)) / d
    return c - h, c + h


def slice_table(df, by):
    """Agreement with the LLM per slice, with a 95% interval and the slice's share of all disagreements."""
    g = df.groupby(by, dropna=False).agg(n=("agree", "size"), agreeing=("agree", "sum"))
    lo, hi = wilson(g.agreeing, g.n)
    g["agreement %"] = 100 * g.agreeing / g.n
    g["95% low"], g["95% high"] = 100 * lo, 100 * hi
    g["% of all disagreements"] = 100 * (g.n - g.agreeing) / max(int((~df.agree).sum()), 1)
    return g.drop(columns="agreeing").round(2)


def confidence(score):
    """Distance of P(CARGO) from the decision: 0.5 = coin toss, 1 = certain."""
    return np.maximum(score, 1 - score)


def coverage_curve(df):
    """Answer the most confident share first: coverage vs agreement among the answered ones."""
    d = df.assign(conf=confidence(df.score)).sort_values("conf", ascending=False)
    n = np.arange(1, len(d) + 1)
    return pd.DataFrame({"coverage %": 100 * n / len(d), "agreement %": 100 * d.agree.cumsum().to_numpy() / n,
                         "threshold": d.conf.to_numpy()})


def coverage_at(val, evals, targets=(0.995, 0.999, 0.9995)):
    """For each target agreement: the confidence threshold chosen on val, and what it gives on
    each eval set (coverage = share the classifier answers alone, the rest goes to the LLM)."""
    curve = coverage_curve(val)
    rows = []
    for target in targets:
        ok = curve[curve["agreement %"] >= 100 * target]
        thr = ok.threshold.iloc[-1] if len(ok) else 1.0
        for name, d in evals.items():
            covered = confidence(d.score) >= thr
            rows.append({"target agreement %": 100 * target, "threshold (from val)": round(thr, 4), "eval set": name,
                         "coverage %": 100 * covered.mean(),
                         "agreement among covered %": 100 * d.agree[covered].mean() if covered.any() else np.nan,
                         "sent to LLM": int((~covered).sum())})
    return pd.DataFrame(rows).round(3)


AUDIT_LABELS = {"c": "CARGO", "t": "TONNAGE", "b": "BOTH", "o": "OTHER", "?": "UNSURE"}


def make_audit_sample(preds, path, n_disagree=200, n_agree=100, model="lr", sets=("test", "test_time"), seed=0):
    """A shuffled sample of disagreements and agreements to label by hand, without seeing either label."""
    d = preds[(preds.model == model) & preds.eval_set.isin(sets)]
    dis, agr = d[~d.agree], d[d.agree]
    s = pd.concat([dis.sample(min(n_disagree, len(dis)), random_state=seed),
                   agr.sample(min(n_agree, len(agr)), random_state=seed)]).sample(frac=1, random_state=seed)
    out = pd.DataFrame({"id": s.id.to_numpy(), "my_label": pd.Series([None] * len(s), dtype="object")})
    duckdb.from_df(out).write_parquet(str(path))
    return len(out)


def label_audit(path, preds, max_chars=3000):
    """Show the unlabelled messages one by one and ask for a label; saves after every answer."""
    from IPython.display import clear_output
    a = duckdb.execute(f"SELECT * FROM read_parquet({lit(path)})").df()
    text = preds.drop_duplicates("id").set_index("id").text
    keys = "  ".join(f"{k} = {v}" for k, v in AUDIT_LABELS.items())
    for i in np.flatnonzero(a.my_label.isna().to_numpy()):
        clear_output(wait=True)
        done = int(a.my_label.notna().sum())
        print(f"{done} of {len(a)} labelled.   {keys}   (blank = skip, q = stop)\n")
        print(text[a.id[i]][:max_chars])
        answer = input("label: ").strip().lower()
        if answer == "q":
            break
        if answer in AUDIT_LABELS:
            a.loc[i, "my_label"] = AUDIT_LABELS[answer]
            duckdb.from_df(a).write_parquet(str(path))
    clear_output(wait=True)
    print(f"{int(a.my_label.notna().sum())} of {len(a)} labelled, saved to {path}")


def audit_results(path, preds, model="lr"):
    """Who agrees with your label - the LLM or the classifier - on disagreements and agreements."""
    a = duckdb.execute(f"SELECT * FROM read_parquet({lit(path)})").df().dropna(subset=["my_label"])
    p = preds[preds.model == model].drop_duplicates("id")[["id", "category", "pred", "agree"]]
    a = a.merge(p, on="id")
    rows = []
    for name, part in (("LLM and classifier disagree", a[~a.agree]), ("they agree", a[a.agree])):
        n = len(part)
        for who, col in (("LLM", "category"), ("classifier", "pred")):
            k = int((part.my_label == part[col]).sum())
            lo, hi = wilson(k, n)
            rows.append({"messages": name, "n labelled": n, "matches your label": who, "%": 100 * k / max(n, 1),
                         "95% low": 100 * float(lo), "95% high": 100 * float(hi)})
        for lab in ("BOTH", "OTHER", "UNSURE"):
            rows.append({"messages": name, "n labelled": n, "matches your label": f"(you said {lab})",
                         "%": 100 * (part.my_label == lab).mean() if n else np.nan})
    return pd.DataFrame(rows).round(1)
