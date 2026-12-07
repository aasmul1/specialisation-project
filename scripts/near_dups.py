#!/usr/bin/env python3
"""Exact and near-duplicate message pairs, the input of the duplicate noise meter (noise_meter.py).

    python scripts/near_dups.py                    # every message in clean/messages_all.parquet
    python scripts/near_dups.py --sample 50000     # a quicker trial on a random subset

Two tiers of "the same message":
  T0  identical cleaned text (lowercase, whitespace collapsed: the h column of clean_raw.py)
  T1  near-duplicates: Jaccard similarity of the word 3-gram shingle sets >= --min-jaccard,
      found with MinHash and LSH banding (Broder 1997; Leskovec, Rajaraman & Ullman, Mining of
      Massive Datasets ch. 3) and then verified with the exact Jaccard, as Lee et al. (2022)
      verify their MinHash candidates.
Numbers stay in the shingles, so position lists that differ only in dates or sizes do not
become near-duplicates; every pair also gets the Jaccard of the numbers in the two texts.
Word 3-grams rather than the 5-grams of web-scale deduplication (Lee et al. 2022; Penedo et al.
2024, FineWeb), because broker messages are short. Texts with fewer than 8 tokens only take
part in T0. Bands and rows are chosen like datasketch's MinHashLSH: minimise the weighted
probability of false positives and false negatives at the threshold, weighted 0.3 / 0.7 in
favour of recall (every candidate is verified exactly anyway).

Writes <data>/noise/
  pairs.parquet     id_a, id_b, tier, jaccard, num_jaccard, shared_numbers, days_apart,
                    same_sender, same_domain, medium_a, medium_b, raw_same, prompt_same,
                    model_same. T0: at most --pairs-per-group sampled pairs per group of
                    identical texts; T1: one message pair per pair of distinct texts.
  clusters.parquet  id, unit (its group of identical texts), cluster80 / cluster90 (connected
                    components of the T1 pairs with Jaccard >= 0.8 / 0.9) and their sizes
  near_dups.json    settings and the counts printed
Prints counts only. Run in a CPU job: bash idun/data_job.sh 02:00:00 16 64G
"""
import argparse, hashlib, json, multiprocessing as mp, os, pathlib, re, time

import duckdb
import numpy as np
import pandas as pd
from scipy import integrate, sparse
from scipy.sparse.csgraph import connected_components

from profile_raw import DATA, lit, pct

TOKEN = re.compile(r"<(?:email|url|phone)>|\d+(?:[.,]\d+)*|[^\W\d_]+")
THOUSANDS = re.compile(r"[.,](?=\d{3}(?!\d))")          # 58,000 -> 58000; 18.50 stays
K, MIN_TOKENS, MAX_CHARS = 3, 8, 20_000
MERSENNE, MAX32 = np.uint64((1 << 61) - 1), np.uint64((1 << 32) - 1)
BUCKET_CAP = 200                                         # larger LSH buckets are sampled
FEAT = {}                                                # worker globals (initializer)


def log(msg, t0=[time.time()]):
    print(f"[{(time.time() - t0[0]) / 60:5.1f} min] {msg}", flush=True)


def h32(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little")


def permutations(num_perm, seed=1):
    """The (a, b) of the hash family (a * x + b) mod (2^61 - 1), as datasketch draws them."""
    rng = np.random.RandomState(seed)
    return (rng.randint(1, MERSENNE, num_perm, dtype=np.uint64),
            rng.randint(0, MERSENNE, num_perm, dtype=np.uint64))


def features(texts, num_perm=256):
    """Per text: MinHash signature (or None if too short), sorted shingle hashes, sorted number hashes."""
    a, b = permutations(num_perm)
    out = []
    for text in texts:
        toks = TOKEN.findall(text[:MAX_CHARS].lower())
        nums = np.unique(np.array([h32(THOUSANDS.sub("", t)) for t in toks if t[0].isdigit()], dtype=np.uint32))
        if len(toks) < MIN_TOKENS:
            out.append((None, np.zeros(0, np.uint32), nums))
            continue
        sh = np.unique(np.array([h32(" ".join(toks[i:i + K])) for i in range(len(toks) - K + 1)], dtype=np.uint64))
        with np.errstate(over="ignore"):                 # uint64 wrap-around, as in datasketch
            sig = (((np.outer(sh, a) + b) % MERSENNE) & MAX32).min(axis=0)
        out.append((sig.astype(np.uint32), sh.astype(np.uint32), nums))
    return out


def optimal_param(threshold, num_perm, w_fp=0.3, w_fn=0.7):
    """Bands b and rows r (b * r <= num_perm) minimising w_fp * P(false positive) + w_fn * P(false negative)."""
    best = None
    for b in range(1, num_perm + 1):
        for r in range(1, num_perm // b + 1):
            fp = integrate.quad(lambda s: 1 - (1 - s ** r) ** b, 0, threshold)[0]
            fn = integrate.quad(lambda s: (1 - s ** r) ** b, threshold, 1)[0]
            err = w_fp * fp + w_fn * fn
            if best is None or err < best[0]:
                best = (err, b, r)
    return best[1], best[2]


def lsh_candidates(sig, valid, b, r, rng):
    """Index pairs (i < j) that share at least one band of rows."""
    idx = np.flatnonzero(valid)
    keys, capped = [], 0
    for band in range(b):
        block = np.ascontiguousarray(sig[idx, band * r:(band + 1) * r])
        _, inv = np.unique(block.view(np.dtype((np.void, block.dtype.itemsize * r))).ravel(), return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.flatnonzero(np.diff(inv[order])) + 1
        for g in np.split(order, bounds):
            if len(g) < 2:
                continue
            if len(g) > BUCKET_CAP:
                g, capped = rng.choice(g, BUCKET_CAP, replace=False), capped + 1
            m = np.sort(idx[g])
            i, j = np.triu_indices(len(m), 1)
            keys.append(m[i].astype(np.int64) * len(sig) + m[j])
    keys = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    return keys // len(sig), keys % len(sig), capped


def _init(path):
    for name in ("sh", "sh_off", "num", "num_off"):
        FEAT[name] = np.load(path / f"{name}.npy", mmap_mode="r")


def _jaccard(a, b, arr, off):
    x, y = arr[off[a]:off[a + 1]], arr[off[b]:off[b + 1]]
    inter = np.intersect1d(x, y, assume_unique=True).size
    union = x.size + y.size - inter
    return inter / union if union else np.nan, inter


def exact_jaccard(chunk):
    i, j = chunk
    out = np.empty((len(i), 3))
    for k, (a, b) in enumerate(zip(i, j)):
        out[k, 0] = _jaccard(a, b, FEAT["sh"], FEAT["sh_off"])[0]
        out[k, 1:] = _jaccard(a, b, FEAT["num"], FEAT["num_off"])
    return out


def concat(arrays):
    off = np.zeros(len(arrays) + 1, np.int64)
    off[1:] = np.cumsum([len(x) for x in arrays])
    return (np.concatenate(arrays) if len(arrays) else np.zeros(0, np.uint32)), off


def message_pairs(units, rng, per_group):
    """T0: up to per_group random pairs of messages inside every group of identical texts."""
    a, b = [], []
    for members in units:
        k = len(members)
        if k < 2:
            continue
        i, j = np.triu_indices(k, 1)
        if len(i) > per_group:
            pick = rng.choice(len(i), per_group, replace=False)
            i, j = i[pick], j[pick]
        a += [members[x] for x in i]
        b += [members[x] for x in j]
    return a, b


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--sample", type=int, default=0, help="use this many random messages (trial run)")
    ap.add_argument("--min-jaccard", type=float, default=0.5)
    ap.add_argument("--num-perm", type=int, default=256)
    ap.add_argument("--pairs-per-group", type=int, default=10)
    a = ap.parse_args()
    os.umask(0o007)                                  # new files: project group only
    out = a.data / "noise"
    tmp = out / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    rng = np.random.default_rng(0)
    stats = {"settings": {k: v for k, v in vars(a).items() if k != "data"} | {"shingle": f"word {K}-grams",
             "min_tokens": MIN_TOKENS, "bucket_cap": BUCKET_CAP}}

    src = a.data / "clean" / "messages_all.parquet"
    sample = f"USING SAMPLE reservoir({a.sample} ROWS) REPEATABLE (0)" if a.sample else ""
    msgs = duckdb.execute(f"""
        SELECT id, h, text, try_cast(created_at AS TIMESTAMP) AS t, sender, domain, medium, raw_h, prompt_h, model
        FROM read_parquet({lit(src)}) {sample}""").df()
    msgs["unit"] = msgs.groupby("h", sort=False).ngroup()
    units = msgs.groupby("unit").indices                  # unit -> row positions in msgs
    n_units = len(units)
    first = np.array([units[u][0] for u in range(n_units)])
    log(f"{len(msgs):,} messages, {n_units:,} distinct texts; {cpus} CPUs")

    # 1. shingles, numbers and MinHash signatures, in parallel
    texts = msgs.text.to_numpy()[first]
    batch = 2000
    with mp.get_context("spawn").Pool(cpus) as pool:
        feats = [f for part in pool.imap(features, (texts[i:i + batch] for i in range(0, n_units, batch)))
                 for f in part]
    valid = np.array([f[0] is not None for f in feats])
    sig = np.zeros((n_units, a.num_perm), np.uint32)
    sig[valid] = np.vstack([f[0] for f in feats if f[0] is not None]) if valid.any() else 0
    sh, sh_off = concat([f[1] for f in feats])
    num, num_off = concat([f[2] for f in feats])
    for name, arr in (("sh", sh), ("sh_off", sh_off), ("num", num), ("num_off", num_off)):
        np.save(tmp / f"{name}.npy", arr)
    n_nums = np.diff(num_off)
    del feats, sh, num
    log(f"signatures for {valid.sum():,} texts ({n_units - valid.sum():,} shorter than {MIN_TOKENS} tokens: T0 only)")

    # 2. LSH candidates, verified with the exact Jaccard
    b, r = optimal_param(a.min_jaccard - 0.05, a.num_perm)    # a bit below, so pairs just above it are found
    p = lambda s: 1 - (1 - s ** r) ** b
    log(f"LSH: {b} bands x {r} rows; P(candidate) at Jaccard 0.5 {p(.5):.3f}, 0.6 {p(.6):.3f}, 0.8 {p(.8):.4f}")
    ci, cj, capped = lsh_candidates(sig, valid, b, r, rng)
    log(f"{len(ci):,} candidate pairs ({capped:,} buckets over {BUCKET_CAP} sampled)")
    chunk = 20_000
    with mp.get_context("spawn").Pool(cpus, initializer=_init, initargs=(tmp,)) as pool:
        res = pool.map(exact_jaccard, [(ci[k:k + chunk], cj[k:k + chunk]) for k in range(0, len(ci), chunk)])
    res = np.vstack(res) if res else np.zeros((0, 3))
    keep = res[:, 0] >= a.min_jaccard
    ui, uj, jac, numj, shared = ci[keep], cj[keep], res[keep, 0], res[keep, 1], res[keep, 2]
    log(f"{keep.sum():,} pairs of distinct texts with Jaccard >= {a.min_jaccard}")

    # 3. clusters: connected components of the near-duplicate graph over texts
    clusters = {}
    for thr in (0.8, 0.9):
        e = jac >= thr
        g = sparse.coo_matrix((np.ones(e.sum()), (ui[e], uj[e])), shape=(n_units, n_units))
        clusters[thr] = connected_components(g, directed=False)[1]

    # 4. message pairs with their attributes
    unit_members = [units[u] for u in range(n_units)]
    t0a, t0b = message_pairs(unit_members, rng, a.pairs_per_group)
    pick = lambda u: np.array([unit_members[x][rng.integers(len(unit_members[x]))] for x in u], dtype=np.int64)
    t1a, t1b = pick(ui), pick(uj)
    ia = np.concatenate([np.array(t0a, np.int64), t1a])
    ib = np.concatenate([np.array(t0b, np.int64), t1b])
    n0 = len(t0a)
    m = msgs
    same = lambda col: (m[col].to_numpy()[ia] == m[col].to_numpy()[ib]) & m[col].notna().to_numpy()[ia]
    unit_nums = n_nums[m.unit.to_numpy()[ia]]
    pairs = pd.DataFrame({
        "id_a": m.id.to_numpy()[ia], "id_b": m.id.to_numpy()[ib],
        "tier": np.where(np.arange(len(ia)) < n0, "T0", "T1"),
        "jaccard": np.concatenate([np.ones(n0), jac]),
        "num_jaccard": np.concatenate([np.where(unit_nums[:n0] > 0, 1.0, np.nan), numj]),
        "shared_numbers": np.concatenate([unit_nums[:n0], shared]).astype(int),
        "days_apart": np.abs((m.t.to_numpy()[ia] - m.t.to_numpy()[ib]) / np.timedelta64(1, "D")),
        "same_sender": same("sender"), "same_domain": same("domain"),
        "medium_a": m.medium.to_numpy()[ia], "medium_b": m.medium.to_numpy()[ib],
        "raw_same": same("raw_h"), "prompt_same": same("prompt_h"),
        "model_same": pd.array(np.where(m.model.isna().to_numpy()[ia] | m.model.isna().to_numpy()[ib], None,
                                        m.model.to_numpy()[ia] == m.model.to_numpy()[ib]), dtype="boolean"),
    })
    unit_size = np.array([len(x) for x in unit_members])
    cl = pd.DataFrame({"id": m.id, "unit": m.unit, "unit_size": unit_size[m.unit],
                       "cluster80": clusters[0.8][m.unit], "cluster90": clusters[0.9][m.unit]})
    for c in ("cluster80", "cluster90"):
        cl[f"{c}_size"] = cl.groupby(c).id.transform("size")
    duckdb.from_df(pairs).write_parquet(str(out / "pairs.parquet"))
    duckdb.from_df(cl).write_parquet(str(out / "clusters.parquet"))

    # 5. report (counts only)
    n = len(m)
    print("\n== Groups of identical texts (T0)")
    big = unit_size[unit_size >= 2]
    print(f"  {len(big):,} groups with 2+ copies hold {pct(big.sum(), n)} of the messages; "
          f"size p50 {np.median(big) if len(big) else 0:.0f}, p99 {np.quantile(big, .99) if len(big) else 0:.0f}, "
          f"max {big.max() if len(big) else 0:,}; {n0:,} message pairs sampled")
    print("\n== Near-duplicate pairs of distinct texts (T1), by Jaccard")
    bins = [a.min_jaccard, .6, .7, .8, .9, .95, 1.0001]
    counts = pd.cut(pd.Series(jac), bins, right=False).value_counts().sort_index()
    for k, v in counts.items():
        print(f"  {str(k):<16} {v:>10,}")
    for thr in (0.8, 0.9):
        size = cl.drop_duplicates(f"cluster{int(thr * 100)}")[f"cluster{int(thr * 100)}_size"]
        multi = size[size >= 2]
        print(f"\n== Clusters at Jaccard >= {thr} (identical texts + near-duplicates)")
        print(f"  {len(multi):,} clusters with 2+ messages hold {pct(multi.sum(), n)} of the messages; "
              f"size p50 {multi.median() if len(multi) else 0:.0f}, p99 {multi.quantile(.99) if len(multi) else 0:.0f}, "
              f"max {multi.max() if len(multi) else 0:,}")
        stats[f"clusters_{thr}"] = {"clusters": int(len(multi)), "messages": int(multi.sum())}
    # chaining check: smallest exact Jaccard inside clusters of 3-50 texts, from the verified pairs
    texts_per = pd.Series(clusters[0.8]).value_counts()
    mid = texts_per[(texts_per >= 3) & (texts_per <= 50)].index
    if len(mid):
        _init(tmp)
        sample_c = rng.choice(mid, min(500, len(mid)), replace=False)
        diam = []
        for c in sample_c:
            mem = np.flatnonzero(clusters[0.8] == c)
            mem = mem[valid[mem]]
            if len(mem) >= 2:
                i, j = np.triu_indices(len(mem), 1)
                diam.append(min(_jaccard(mem[x], mem[y], FEAT["sh"], FEAT["sh_off"])[0] for x, y in zip(i, j)))
        diam = np.array(diam)
        print(f"\n== Chaining: lowest Jaccard between two texts of the same 0.8 cluster ({len(diam)} clusters of 3-50 texts)")
        print(f"  p10 {np.quantile(diam, .1):.2f}  p50 {np.median(diam):.2f}; clusters whose two most different "
              f"texts are below 0.5: {100 * np.mean(diam < 0.5):.1f}%")
        stats["chaining_share_below_0.5"] = float(np.mean(diam < 0.5))
    stats |= {"messages": n, "texts": n_units, "t0_pairs": n0, "t1_pairs": int(keep.sum()),
              "lsh": {"bands": b, "rows": r, "candidates": int(len(ci)), "capped_buckets": int(capped)},
              "t1_by_jaccard": {str(k): int(v) for k, v in counts.items()}}
    (out / "near_dups.json").write_text(json.dumps(stats, indent=1))
    FEAT.clear()                                     # release the memory maps before deleting the files
    for f in tmp.glob("*.npy"):
        f.unlink()
    print(f"\nwrote {out}/pairs.parquet ({len(pairs):,} pairs), clusters.parquet, near_dups.json")


if __name__ == "__main__":
    main()
