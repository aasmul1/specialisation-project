#!/usr/bin/env python3
"""Clusters, a 2-D map and neighbour agreement from the message embeddings - no labels needed.

    python scripts/embed_map.py --run qwen3e-4b

Reads <data>/embed/<run>/ (embed_messages.py) and clean/messages_all.parquet.
1. Clusters: k-means (--k-clusters, default 40) on the unit-length embeddings, which for unit vectors groups by
   cosine similarity; --method hdbscan uses HDBSCAN on PCA-50 of --cluster-sample texts instead ("leaf"
   selection). Plain HDBSCAN on PCA gave one giant cluster on the real data - it needs UMAP-like reduction.
   Each cluster is described by its mix of LLM categories, departments and media, and by c-TF-IDF terms
   (Grootendorst 2022, BERTopic) that at least --min-senders senders use, so one sender's template or
   signature is not shown as a topic; English stop words are left out.
2. A 2-D map: t-SNE (scikit-learn) of --map-sample texts, for the notebook.
3. Neighbour agreement, local voting as in Zhu, Dong & Liu (2022, SimiFeat): the share of a text's k nearest
   neighbours whose LLM category is the same as its own - over all neighbours, and over neighbours from other
   senders only (rules out one sender's templates). A label that disagrees with its neighbourhood is suspect.
UMAP is the usual choice for 1-2 but needs numba, which conflicts with numpy here; PCA + t-SNE need nothing new.

Writes <data>/embed/<run>/map.parquet (row, h, label, sender, department, medium, month, n_messages, cluster,
x, y for the mapped texts, agree_all, agree_other) and map.json. Prints counts and rates; [names] lines hold
category names and cluster terms.
"""
import argparse, json, os, pathlib, time
from collections import Counter

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from distinctive_ngrams import tokens
from profile_raw import DATA, lit, pct


def log(msg, t0=[time.time()]):
    print(f"[{(time.time() - t0[0]) / 60:5.1f} min] {msg}", flush=True)


def unit_table(data, units):
    """Per distinct text: majority category, sender, department, medium; first month; and the text."""
    m = duckdb.execute(f"""
        SELECT h, mode(category) AS label, mode(sender) AS sender, mode(department) AS department,
               mode(medium) AS medium, strftime(min(try_cast(created_at AS TIMESTAMP)), '%Y-%m') AS month,
               count(DISTINCT category) AS n_labels, any_value(text ORDER BY id) AS text
        FROM read_parquet({lit(data / 'clean' / 'messages_all.parquet')}) GROUP BY h""").df()
    return units.merge(m, on="h", how="left").sort_values("row").reset_index(drop=True)


def ctfidf(texts, clusters, senders, min_senders, top=8):
    """c-TF-IDF: terms frequent in a cluster and rare across clusters, from terms min_senders senders use."""
    docs = pd.DataFrame({"c": clusters, "t": texts, "s": senders})
    docs = docs[docs.c >= 0]
    if docs.empty:
        return {}
    keep = lambda w: len(w) > 2 and not w.startswith("<") and w not in ENGLISH_STOP_WORDS
    vec = CountVectorizer(analyzer=lambda t: [w for w in tokens(t) if keep(w)], min_df=5, max_features=50_000)
    X = vec.fit_transform(docs.t)
    names = vec.get_feature_names_out()
    by_sender = pd.DataFrame({"s": docs.s.to_numpy()}).groupby("s").indices
    used = np.zeros(len(names), int)                  # senders using each term
    for rows in by_sender.values():
        used += (X[rows].sum(axis=0) > 0).A1
    labels = np.sort(docs.c.unique())
    C = np.vstack([X[(docs.c == c).to_numpy()].sum(axis=0).A1 for c in labels]).astype(float)
    tf = C / np.maximum(C.sum(axis=1, keepdims=True), 1)
    idf = np.log(1 + C.sum(axis=1).mean() / np.maximum(C.sum(axis=0), 1))
    score = tf * idf * (used >= min_senders)
    return {int(c): [names[j] for j in np.argsort(-score[i])[:top] if score[i, j] > 0] for i, c in enumerate(labels)}


def agreement(knn_idx, label, sender, k):
    """Share of the first k neighbours with the same label: all, and only those from other senders."""
    nl, ns = label[knn_idx[:, :k]], sender[knn_idx[:, :k]]
    same = nl == label[:, None]
    other = ns != sender[:, None]
    agree_all = same.mean(axis=1)
    n_other = other.sum(axis=1)
    agree_other = np.where(n_other > 0, (same & other).sum(axis=1) / np.maximum(n_other, 1), np.nan)
    return agree_all, agree_other


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--run", default="qwen3e-4b")
    ap.add_argument("--method", choices=["kmeans", "hdbscan"], default="kmeans")
    ap.add_argument("--k-clusters", type=int, default=40)
    ap.add_argument("--cluster-sample", type=int, default=60_000, help="hdbscan only")
    ap.add_argument("--min-cluster-size", type=int, default=150, help="hdbscan only")
    ap.add_argument("--map-sample", type=int, default=30_000)
    ap.add_argument("--k", type=int, default=10, help="neighbours used for the agreement")
    ap.add_argument("--min-senders", type=int, default=10, help="senders a cluster term must be used by")
    a = ap.parse_args()
    os.umask(0o007)
    d = a.data / "embed" / a.run
    rng = np.random.default_rng(0)
    units = duckdb.execute(f"SELECT * FROM read_parquet({lit(d / 'units.parquet')})").df()
    emb = np.load(d / "emb.npy").astype(np.float32)
    knn_idx = np.load(d / "knn_idx.npy")
    u = unit_table(a.data, units)
    n = len(u)
    log(f"{n:,} texts, {emb.shape[1]} dimensions")

    # 1. clusters
    Z = PCA(n_components=min(50, emb.shape[1], n - 1), random_state=0).fit_transform(emb)
    if a.method == "kmeans":
        k = min(a.k_clusters, n)
        km = MiniBatchKMeans(n_clusters=k, batch_size=8192, n_init=3, random_state=0).fit(emb)
        cluster = km.labels_
        log(f"k-means: {k} clusters on all {n:,} texts")
    else:
        sample = rng.choice(n, min(a.cluster_sample, n), replace=False)
        hd = HDBSCAN(min_cluster_size=min(a.min_cluster_size, max(5, len(sample) // 20)), min_samples=10,
                     cluster_selection_method="leaf", copy=True).fit(Z[sample])
        clustered = sample[hd.labels_ >= 0]
        cluster = np.full(n, -1)
        if len(clustered):
            nn = NearestNeighbors(n_neighbors=1).fit(Z[clustered])
            cluster = hd.labels_[hd.labels_ >= 0][nn.kneighbors(Z, return_distance=False)[:, 0]]
            cluster[sample] = hd.labels_                   # the sample keeps its own (incl. noise = -1)
        log(f"HDBSCAN on {len(sample):,} texts: {hd.labels_.max() + 1} clusters, "
            f"{100 * np.mean(hd.labels_ < 0):.1f}% of the sample left as noise")
    u["cluster"] = cluster

    # 2. map
    ms = rng.choice(n, min(a.map_sample, n), replace=False)
    xy = TSNE(n_components=2, init="pca", random_state=0, perplexity=min(30, len(ms) // 4),
              n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))).fit_transform(Z[ms])
    u["x"], u["y"] = np.nan, np.nan
    u.loc[ms, "x"], u.loc[ms, "y"] = xy[:, 0], xy[:, 1]
    log(f"t-SNE map of {len(ms):,} texts")

    # 3. neighbour agreement
    lab = u.label.astype(str).to_numpy()
    snd = u.sender.fillna("none").astype(str).to_numpy()
    u["agree_all"], u["agree_other"] = agreement(knn_idx, lab, snd, min(a.k, knn_idx.shape[1]))

    terms = ctfidf(u.text, u.cluster, snd, a.min_senders)
    duckdb.from_df(u.drop(columns="text")).write_parquet(str(d / "map.parquet"))

    # report
    w = u.n_messages
    print("\n== Clusters (messages, not distinct texts)")
    sizes = u.groupby("cluster").n_messages.sum().sort_values(ascending=False)
    print(f"  {int((sizes.index >= 0).sum())} clusters; unclustered (noise) {pct(int(sizes.get(-1, 0)), int(w.sum()))}")
    mix = pd.crosstab(u.cluster, u.label, values=w, aggfunc="sum").fillna(0)
    mix = (100 * mix.div(mix.sum(axis=1), axis=0)).round(0)
    print("  [names] the 25 largest clusters: messages, LLM category mix (%), terms used by "
          f"{a.min_senders}+ senders")
    for c in [c for c in sizes.index if c >= 0][:25]:
        top_mix = ", ".join(f"{k} {int(v)}" for k, v in mix.loc[c].sort_values(ascending=False).items() if v >= 5)
        print(f"  {c:>4} {int(sizes[c]):>9,}  {top_mix:<40}  {' '.join(terms.get(int(c), []))}")

    print(f"\n== Neighbour agreement: share of the {a.k} nearest texts with the same LLM category")
    rows = []
    for label, g in u.groupby("label"):
        rows.append({"label": label, "texts": len(g), "mean (all)": g.agree_all.mean(),
                     "mean (other senders)": g.agree_other.mean(),
                     "% texts <= 0.3 (all)": 100 * (g.agree_all <= 0.3).mean(),
                     "% texts <= 0.3 (other senders)": 100 * (g.agree_other <= 0.3).mean()})
    ag = pd.DataFrame(rows).sort_values("texts", ascending=False).round(3)
    print(ag.to_string(index=False))
    maj = np.array([Counter(r).most_common(1)[0][0] for r in lab[knn_idx[:, :a.k]]])
    conf = pd.crosstab(pd.Series(lab, name="LLM label"), pd.Series(maj, name="neighbours' majority"))
    print("\n[names] LLM label (rows) x majority label of its neighbours (columns), % of the row")
    print((100 * conf.div(conf.sum(axis=1), axis=0)).round(1).to_string())

    (d / "map.json").write_text(json.dumps({
        "settings": {k: v for k, v in vars(a).items() if k != "data"},
        "clusters": int((sizes.index >= 0).sum()), "terms": {str(k): v for k, v in terms.items()},
        "agreement": ag.to_dict("records")}, indent=1, default=float))
    print(f"\nwrote {d}/map.parquet, map.json")


if __name__ == "__main__":
    main()
