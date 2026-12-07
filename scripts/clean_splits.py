#!/usr/bin/env python3
"""Fixed train / val / test split of the cleaned CARGO / TONNAGE set, shared by every model.

    python scripts/clean_splits.py              # writes <data>/clean/splits.parquet (once)
    python scripts/clean_splits.py --resplit    # new split (changes every score)

Columns of splits.parquet:
  split         the last --time-months months -> test_time (does the language drift?);
                everything earlier -> train / val / test, 80/10/10 grouped by sender, so
                test scores are for senders no model has seen (messages without a sender
                are their own group)
  split_random  the same rows and sizes, assigned at random - a model that scores clearly
                higher on this split has learnt to recognise senders, not the language
  domain_seen   for test rows: is the sender's company (e-mail domain) in train? Scores on
                the unseen part show how a model does on companies it never saw
Prints counts only.
"""
import argparse, os, pathlib
from collections import Counter

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from profile_raw import DATA, lit, pct


def grouped_split(y, groups, seeds):
    """Fold 0 of a 10-fold sender-grouped split is test, fold 1 is val. Of `seeds` shuffles,
    keep the one whose test and val sizes and class shares are closest to the whole set."""
    target, share = len(y) / 10, np.mean(y == "CARGO")
    best, best_cost = None, None
    for seed in range(seeds):
        folds = list(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed).split(y, y, groups))
        test, val = folds[0][1], folds[1][1]
        cost = sum(abs(len(ix) - target) / target + abs(np.mean(y[ix] == "CARGO") - share) for ix in (test, val))
        if best_cost is None or cost < best_cost:
            best, best_cost = (test, val), cost
    split = np.full(len(y), "train", dtype=object)
    split[best[0]], split[best[1]] = "test", "val"
    return split


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--time-months", type=int, default=2, help="newest months held out as test_time")
    ap.add_argument("--seeds", type=int, default=20, help="shuffles tried for a balanced split")
    ap.add_argument("--resplit", action="store_true")
    a = ap.parse_args()
    os.umask(0o007)                                  # new files: project group only
    clean = a.data / "clean" / "messages.parquet"
    out = a.data / "clean" / "splits.parquet"
    if out.exists() and not a.resplit:
        raise SystemExit(f"{out} exists - every model uses it; pass --resplit to make a new one")

    df = duckdb.execute(f"""SELECT id, category, coalesce(sender, 'id:' || id) AS grp, domain,
                                   try_cast(created_at AS TIMESTAMP) AS t
                            FROM read_parquet({lit(clean)})""").df()
    newest = df.t.max()
    cutoff = (newest.to_period("M") - (a.time_months - 1)).to_timestamp()
    late = (df.t >= cutoff).to_numpy()
    print(f"{len(df):,} messages, {df.t.min():%Y-%m-%d} .. {newest:%Y-%m-%d}; test_time from {cutoff:%Y-%m-%d}")

    df["split"] = "test_time"
    early = np.flatnonzero(~late)
    y, groups = df.category.to_numpy()[early], df.grp.to_numpy()[early]
    df.loc[df.index[early], "split"] = grouped_split(y, groups, a.seeds)

    rng = np.random.default_rng(0)                      # same sizes, rows shuffled
    df["split_random"] = "test_time"
    df.loc[df.index[early], "split_random"] = rng.permutation(df.split.to_numpy()[early])

    train_domains = set(df.domain[(df.split == "train") & df.domain.notna()])
    test = df.split == "test"
    df["domain_seen"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df.loc[test, "domain_seen"] = df.domain[test].isin(train_domains) & df.domain[test].notna()

    print(f"\n{'split':<12} {'rows':>20} {'% CARGO':>8} {'senders':>8}   period")
    for s in ("train", "val", "test", "test_time"):
        part = df[df.split == s]
        print(f"{s:<12} {pct(len(part), len(df))} {100 * (part.category == 'CARGO').mean():8.1f} "
              f"{part.grp.nunique():8,}   {part.t.min():%Y-%m-%d} .. {part.t.max():%Y-%m-%d}")
    shared = set(df.grp[df.split == "train"]) & set(df.grp[df.split.isin(["val", "test"])])
    print(f"senders in both train and val/test: {len(shared)} (should be 0)")
    seen = Counter(df.domain_seen[test].fillna(False))
    print(f"test rows whose company (domain) is also in train: {pct(seen[True], test.sum())}; "
          f"unseen: {pct(seen[False], test.sum())}")

    duckdb.from_df(df[["id", "split", "split_random", "domain_seen"]]).write_parquet(str(out))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
