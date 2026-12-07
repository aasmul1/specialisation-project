#!/usr/bin/env python3
"""Duplicate noise meter: how often does the labelling LLM give the same message different answers?

    python scripts/noise_meter.py

Idea: copies of the same message should get the same category and the same extraction, so
the disagreement inside groups of duplicates is a lower bound on the LLM's error rate - no
gold labels needed, provided the groups really hold the same content (check that with the
pair review in notebook/noise_meter.ipynb). Same input, different label is "variation-based"
annotation error detection (Dickinson & Meurers 2003; Klie, Webber & Gurevych 2023).

Reads <data>/clean/messages_all.parquet (clean_raw.py --all) and <data>/noise/ from
near_dups.py, plus noise/pair_review.parquet if you have reviewed pairs. Reports
  coverage      how much of the data has duplicates at all
  purity        reviewed share of pairs that really are the same content, per similarity bin
  category      pair disagreement per bin (6 classes / cargo-tonnage families / CARGO vs TONNAGE);
                per cluster level: share of clusters with 2+ labels, the lower bound
                sum(cluster size - majority count) / sum(cluster size) with a cluster
                bootstrap, and Krippendorff's alpha (nominal) next to raw agreement
  extraction    for pairs with the same category: parsed_result compared item by item
                (evaluate.match) and field by field - same value / different value / only in
                one of them (as ExtractBench separates wrong values from omissions)
  breakdown     on pairs whose raw text is identical (any difference comes from the labelling):
                how much is explained by days between them, model version, prompt, medium
Prints counts and rates only; writes noise/metrics.json.
"""
import argparse, json, pathlib, sys
from collections import Counter, defaultdict

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "llm"))
from common import strip_nulls                       # noqa: E402  (scripts/llm)
from evaluate import match                           # noqa: E402

from clf_explain import wilson                       # noqa: E402
from profile_raw import DATA, lit, pct               # noqa: E402

BINS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]
BIN_ORDER = ["identical text", "0.95-1.00", "0.90-0.95", "0.80-0.90", "0.70-0.80", "0.60-0.70", "0.50-0.60"]
FAMILY = {"CARGO": "cargo", "CARGO_LIST": "cargo", "TONNAGE": "tonnage", "TONNAGE_LIST": "tonnage",
          "TONNAGE_AND_CARGO": "both", "OTHER": "other"}
GROUPS = ["identity", "quantity", "location", "date", "free text", "other", "resolver (*Clean)"]
PURE = 0.95                                          # a bin counts as pure from this reviewed share


def field_group(name):
    """Field name -> group. *Clean fields come from a lookup after the LLM, so they are kept apart."""
    n = name.lower()
    if "clean" in n:
        return "resolver (*Clean)"
    if "comment" in n or "guidance" in n or "terms" in n:
        return "free text"
    if "date" in n or "laycan" in n or "period" in n:
        return "date"
    if any(k in n for k in ("port", "location", "area")):
        return "location"
    if any(k in n for k in ("name", "charterer", "operator", "owner")):
        return "identity"
    if any(k in n for k in ("dwt", "dwcc", "size", "year", "commission", "amount", "rate")):
        return "quantity"
    return "other"


def items(parsed):
    """parsed_result -> list of item dicts (an object is one item; null / invalid -> none)."""
    try:
        x = json.loads(parsed) if parsed else None
    except (TypeError, json.JSONDecodeError):
        return []
    x = strip_nulls(x)
    if isinstance(x, dict):
        return [x]
    return [i for i in x if isinstance(i, dict)] if isinstance(x, list) else []


def compare(pa, pb):
    """Field outcomes between two extractions: Counter of (field, 'same' | 'different' | 'one side')."""
    out = Counter()
    for ga, gb in match(items(pa), items(pb)):
        da, db = dict(ga), dict(gb)
        for k in da.keys() | db.keys():
            out[(k, "one side" if (k in da) != (k in db) else "same" if da[k] == db[k] else "different")] += 1
    return out


def bin_of(df):
    b = pd.cut(df.jaccard, BINS, right=False, labels=BIN_ORDER[:0:-1])
    return pd.Series(np.where(df.tier == "T0", "identical text", b.astype(str)), index=df.index)


def rate(df, by, flag):
    """Share of rows where flag is true, per group, with a 95% Wilson interval."""
    g = df.groupby(by, observed=True)[flag].agg(n="size", k="sum")
    lo, hi = wilson(g.k, g.n)
    g["%"], g["95% low"], g["95% high"] = 100 * g.k / g.n, 100 * lo, 100 * hi
    return g.drop(columns="k").round(2)


def krippendorff_nominal(groups):
    """Krippendorff's alpha (nominal) over groups of labels; every group is one unit rated len(group) times."""
    n = d_obs = 0.0
    n_c = Counter()
    for labels in groups:
        m = len(labels)
        if m < 2:
            continue
        cnt = Counter(labels)
        n += m
        n_c.update(cnt)
        d_obs += (m * m - sum(v * v for v in cnt.values())) / (m - 1)
    if n < 2:
        return np.nan
    d_exp = (n * n - sum(v * v for v in n_c.values())) / (n - 1)
    return 1 - d_obs / d_exp if d_exp else np.nan


def cluster_noise(df, cluster_col, label_col, n_boot=1000, seed=0):
    """Clusters with 2+ messages: share with more than one label, lower bound on the error rate
    (minority messages / all messages, with a 95% interval from resampling clusters), alpha."""
    g = df[df.groupby(cluster_col)[cluster_col].transform("size") >= 2]
    if g.empty:
        return {"clusters": 0}
    per = g.groupby(cluster_col)[label_col].agg(lambda s: s.tolist())
    size = per.map(len).to_numpy()
    minority = per.map(lambda s: len(s) - Counter(s).most_common(1)[0][1]).to_numpy()
    rng = np.random.default_rng(seed)
    boot = [minority[i].sum() / size[i].sum() for i in (rng.integers(0, len(size), len(size)) for _ in range(n_boot))]
    pair_agree = sum(sum(v * (v - 1) for v in Counter(s).values()) for s in per) / max(sum(m * (m - 1) for m in size), 1)
    return {"clusters": int(len(size)), "messages": int(size.sum()),
            "% clusters with 2+ labels": 100 * float(np.mean(minority > 0)),
            "lower bound on error %": 100 * minority.sum() / size.sum(),
            "95% low": 100 * float(np.quantile(boot, .025)), "95% high": 100 * float(np.quantile(boot, .975)),
            "mean minority share per cluster %": 100 * float(np.mean(minority / size)),
            "alpha (nominal)": krippendorff_nominal(per), "raw pair agreement %": 100 * pair_agree}


def load(data, max_pairs_per_bin=500_000):
    """Messages, pairs (a fixed random sample of at most max_pairs_per_bin per similarity bin -
    rates per bin stay unbiased, memory stays small), clusters and the pair review."""
    msgs = duckdb.execute(f"""SELECT id, category, parsed_result, medium, department
                              FROM read_parquet({lit(data / 'clean' / 'messages_all.parquet')})""").df()
    msgs = msgs.drop_duplicates("id")                # one id was in the export twice
    edges = [(0.95, "0.95-1.00"), (0.9, "0.90-0.95"), (0.8, "0.80-0.90"), (0.7, "0.70-0.80"), (0.6, "0.60-0.70")]
    case = ("CASE WHEN tier = 'T0' THEN 'identical text' "
            + " ".join(f"WHEN jaccard >= {lo} THEN '{label}'" for lo, label in edges) + " ELSE '0.50-0.60' END")
    pairs = duckdb.execute(f"""
        SELECT * FROM (SELECT *, {case} AS bin FROM read_parquet({lit(data / 'noise' / 'pairs.parquet')}))
        WHERE id_a <> id_b
        QUALIFY row_number() OVER (PARTITION BY bin ORDER BY hash(id_a, id_b)) <= {max_pairs_per_bin}""").df()
    clusters = duckdb.execute(f"SELECT * FROM read_parquet({lit(data / 'noise' / 'clusters.parquet')})").df()
    review = data / "noise" / "pair_review.parquet"
    review = duckdb.execute(f"SELECT * FROM read_parquet({lit(review)})").df() if review.exists() else None
    cat = msgs.set_index("id").category
    pairs["cat_a"], pairs["cat_b"] = cat.reindex(pairs.id_a).to_numpy(), cat.reindex(pairs.id_b).to_numpy()
    pairs["differ_6"] = pairs.cat_a != pairs.cat_b
    pairs["differ_family"] = pairs.cat_a.map(FAMILY) != pairs.cat_b.map(FAMILY)
    pairs["cargo_tonnage"] = pairs.cat_a.isin(["CARGO", "TONNAGE"]) & pairs.cat_b.isin(["CARGO", "TONNAGE"])
    clusters = clusters.drop_duplicates("id").merge(msgs[["id", "category"]], on="id")
    return msgs, pairs, clusters, review


def purity(review):
    """Reviewed pairs per bin. Answers: s = same content, k = same message but a date or number
    changed (e.g. an updated position list), d = different. For the category both s and k count
    as the same message ('pure'); for the extraction only s does ('pure for extraction')."""
    r = review[review.answer.isin(["s", "k", "d"])]
    if r.empty:
        return pd.DataFrame()
    r = r.assign(same_message=r.answer.isin(["s", "k"]), same_content=r.answer == "s")
    t = rate(r, "bin", "same_message").rename(columns={"%": "% same message (s+k)"})
    t["% same content (s)"] = rate(r, "bin", "same_content")["%"]
    t["pure"] = (t["% same message (s+k)"] >= 100 * PURE) & (t.n >= 20)
    t["pure for extraction"] = (t["% same content (s)"] >= 100 * PURE) & (t.n >= 20)
    return t.reindex([b for b in BIN_ORDER if b in t.index])


def extraction(pairs, msgs, max_pairs=300_000, seed=0):
    """Field outcomes for pairs with the same category; one row per pair with summary flags."""
    p = pairs[~pairs.differ_6]
    if len(p) > max_pairs:                           # keep every bin, sample within
        p = p.groupby("bin").sample(frac=1, random_state=seed).groupby("bin").head(max_pairs // len(BIN_ORDER))
    parsed = msgs.set_index("id").parsed_result
    rows, fields = [], defaultdict(Counter)
    for pa, pb in zip(parsed.reindex(p.id_a), parsed.reindex(p.id_b)):
        c = compare(pa, pb)
        flags = {"same item count": len(items(pa)) == len(items(pb))}
        diff_groups = set()
        for (k, outcome), v in c.items():
            fields[k][outcome] += v
            if outcome != "same":
                diff_groups.add(field_group(k))
        for grp in GROUPS:
            flags[f"differs: {grp}"] = grp in diff_groups
        flags["any difference (not *Clean)"] = bool(diff_groups - {"resolver (*Clean)"})
        flags["any difference (not *Clean, not dates)"] = bool(diff_groups - {"resolver (*Clean)", "date"})
        rows.append(flags)
    out = pd.concat([p.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    per_field = pd.DataFrame(fields).T.fillna(0)
    for col in ("same", "different", "one side"):
        if col not in per_field:
            per_field[col] = 0
    per_field["compared"] = per_field.sum(axis=1)
    per_field["% different value"] = 100 * per_field.different / per_field.compared
    per_field["% only in one"] = 100 * per_field["one side"] / per_field.compared
    per_field["group"] = per_field.index.map(field_group)
    return out, per_field.sort_values("compared", ascending=False)


def breakdown(ex):
    """Identical raw text only: how the disagreement depends on time, model, prompt and medium."""
    d = ex[(ex.tier == "T0") & ex.raw_same].copy()
    if d.empty:
        return d
    d["days"] = pd.cut(d.days_apart, [-1, 0.999, 7, 1e9], labels=["same day", "1-7 days", "over 7 days"])
    d["model"] = d.model_same.map({True: "same model", False: "different model"}).fillna("model unknown")
    d["prompt"] = np.where(d.prompt_same, "same prompt", "different / no prompt")
    d["media"] = np.where(d.medium_a == d.medium_b, d.medium_a.astype(str), "mixed")
    d["unexplained"] = (d.days == "same day") & (d.model == "same model") & d.prompt_same
    return d


def make_review_sample(pairs, path, per_bin=30, seed=0):
    """per_bin random pairs from every similarity bin, shuffled, for the purity review."""
    s = pairs.groupby("bin").sample(frac=1, random_state=seed).groupby("bin").head(per_bin)
    s = s.sample(frac=1, random_state=seed)[["id_a", "id_b", "bin"]].reset_index(drop=True)
    s["answer"] = pd.Series([None] * len(s), dtype="object")
    duckdb.from_df(s).write_parquet(str(path))
    return len(s)


def review_pairs(path, text, max_chars=2500):
    """Show the unreviewed pairs side by side - no labels, no extraction - and ask: same content?
    s = same, k = same message but a date or number changed, d = different, ? = cannot tell,
    blank = skip, q = stop. Saved after every answer."""
    import html
    from IPython.display import HTML, clear_output, display
    r = duckdb.execute(f"SELECT * FROM read_parquet({lit(path)})").df()
    box = ('<div style="flex:1;min-width:0;background:#fcfcfb;color:#0b0b0b;border:1px solid #e1e0d9;'
           'border-radius:6px;padding:8px;white-space:pre-wrap;word-break:break-word;'
           'font:12px ui-monospace,Consolas,monospace">{}</div>')
    for i in np.flatnonzero(r.answer.isna().to_numpy()):
        clear_output(wait=True)
        print(f"{int(r.answer.notna().sum())} of {len(r)} reviewed.  Same content (same order / same "
              f"vessels, sizes, dates)?\n  s = same   k = same message, but a date or number changed   "
              f"d = different   ? = cannot tell   blank = skip   q = stop")
        a, b = (html.escape(str(text.get(x, ""))[:max_chars]) for x in (r.id_a[i], r.id_b[i]))
        display(HTML(f'<div style="display:flex;gap:10px">{box.format(a)}{box.format(b)}</div>'))
        answer = input("same content? ").strip().lower()
        if answer == "q":
            break
        if answer in ("s", "k", "d", "?"):
            r.loc[i, "answer"] = answer
            duckdb.from_df(r).write_parquet(str(path))
    clear_output(wait=True)
    print(f"{int(r.answer.notna().sum())} of {len(r)} reviewed, saved to {path}")


def show(title, df):
    print(f"\n== {title}")
    print(df.to_string() if len(df) else "  (none)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--max-pairs", type=int, default=300_000, help="pairs compared field by field")
    a = ap.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 30)
    msgs, pairs, clusters, review = load(a.data)
    metrics = {}

    n = len(msgs)
    for col, name in (("unit_size", "identical text"), ("cluster90_size", "cluster >= 0.9"),
                      ("cluster80_size", "cluster >= 0.8")):
        k = int((clusters[col] >= 2).sum())
        print(f"{name:<16} messages with at least one copy: {pct(k, n)}")
        metrics[f"coverage {name}"] = k / n

    pur = purity(review) if review is not None else pd.DataFrame()
    show("Purity: reviewed pairs that are the same content", pur)
    pure_bins = set(pur.index[pur.pure]) if len(pur) else set()
    if not len(pur):
        print("  no pair review yet - the bounds below assume every bin is pure (notebook/noise_meter.ipynb)")
    metrics["purity"] = pur.reset_index().to_dict("records") if len(pur) else []

    order = lambda t: t.reindex([b for b in BIN_ORDER if b in t.index])
    cat = pd.concat({"6 classes": rate(pairs, "bin", "differ_6")["%"],
                     "families": rate(pairs, "bin", "differ_family")["%"],
                     "CARGO vs TONNAGE": rate(pairs[pairs.cargo_tonnage], "bin", "differ_6")["%"],
                     "pairs": rate(pairs, "bin", "differ_6")["n"]}, axis=1)
    show("Category: % of pairs with different labels, by similarity", order(cat))
    show("Category: same, only pairs whose numbers are identical (num_jaccard = 1)",
         order(rate(pairs[pairs.num_jaccard == 1], "bin", "differ_6")))
    metrics["category by bin"] = order(cat).reset_index().to_dict("records")

    print("\n== Category: clusters (lower bound = minority messages / messages in clusters)")
    cl_rows = {}
    for col in ("unit", "cluster90", "cluster80"):
        cl_rows[col] = cluster_noise(clusters, col, "category")
        ct = clusters[clusters.category.isin(["CARGO", "TONNAGE"])]
        cl_rows[f"{col}, CARGO vs TONNAGE"] = cluster_noise(ct, col, "category")
    cl_t = pd.DataFrame(cl_rows).T.round(3)
    print(cl_t.to_string())
    metrics["category clusters"] = cl_t.reset_index().to_dict("records")

    ex, per_field = extraction(pairs, msgs, a.max_pairs)
    flags = ["same item count", "any difference (not *Clean)", "any difference (not *Clean, not dates)"] + \
            [f"differs: {g}" for g in GROUPS]
    ext = pd.concat({f: rate(ex, "bin", f)["%"] for f in flags} | {"pairs": rate(ex, "bin", flags[0])["n"]}, axis=1)
    show("Extraction (same category): % of pairs, by similarity", order(ext).T)
    metrics["extraction by bin"] = order(ext).reset_index().to_dict("records")
    top = per_field[per_field.compared >= 100].head(30)[["group", "compared", "% different value", "% only in one"]]
    show("[names] Extraction fields, all compared pairs (the 30 most frequent)", top.round(1))
    metrics["fields"] = top.reset_index().rename(columns={"index": "field"}).to_dict("records")

    bd = breakdown(ex)
    if len(bd):
        print(f"\n== Breakdown: {len(bd):,} pairs with identical raw text - any difference in the extraction")
        for col in ("days", "model", "prompt", "media"):
            print(rate(bd, col, "any difference (not *Clean)").join(
                rate(bd, col, "any difference (not *Clean, not dates)")["%"].rename("% not dates")).to_string(), "\n")
        un = bd[bd.unexplained]
        res = {f: rate(un.assign(all=1), "all", f).iloc[0].to_dict() if len(un) else {} for f in flags[1:]}
        print(f"== Unexplained: same raw text, same prompt, same model, same day ({len(un):,} pairs)")
        for f, r in res.items():
            if r:
                print(f"  {f:<42} {r['%']:6.2f}%  [{r['95% low']:.2f}, {r['95% high']:.2f}]")
        metrics["unexplained"] = {"pairs": int(len(un)), **{f: r.get("%") for f, r in res.items()}}
        try:                                         # odds ratios, all factors at once
            from sklearn.linear_model import LogisticRegression
            X = pd.get_dummies(bd[["days", "model", "prompt", "media"]].astype(str), drop_first=True)
            y = bd["any difference (not *Clean)"].astype(int)
            if y.nunique() == 2:
                lr = LogisticRegression(max_iter=1000).fit(X, y)
                show("Logistic regression on 'any difference (not *Clean)': odds ratios",
                     pd.Series(np.exp(lr.coef_[0]), index=X.columns).round(2).to_frame("odds ratio"))
        except ImportError:
            pass
    (a.data / "noise" / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    print(f"\nwrote {a.data / 'noise' / 'metrics.json'}")


if __name__ == "__main__":
    main()
