#!/usr/bin/env python3
"""Which words, bigrams and trigrams separate CARGO from TONNAGE messages?

    python scripts/distinctive_ngrams.py                      # 50k messages per class
    python scripts/distinctive_ngrams.py --per-class 200000 --top 60

Reads <data>/clean/messages.parquet (clean_raw.py). Text is lowercased, numbers become
<num> and punctuation is dropped, so "58,000 dwt" and "63.5k dwt" both count as
"<num> dwt". Counts are per message (document frequency), so a 50-line position list
counts "dwt" once. n-grams are ranked by the log-odds ratio with an informative
Dirichlet prior (Monroe, Colaresi & Quinn 2008): z > 0 leans CARGO, z < 0 TONNAGE.

Privacy: only n-grams used by at least --min-senders senders from --min-domains
domains are shown, which keeps one company's vessel or client names out. The lists
still come from the messages - read them before sharing. Also prints a few
structural differences (lines, digits, capitals) per class.
"""
import argparse, math, pathlib, re
from collections import Counter, defaultdict

import duckdb

from profile_raw import DATA, lit

NUM = re.compile(r"\d+(?:[.,]\d+)*")
TOKEN = re.compile(r"<(?:num|email|url|phone)>|[^\W\d_]+")
CLASSES = ("CARGO", "TONNAGE")


def tokens(text):
    return TOKEN.findall(NUM.sub(" <num> ", text.lower()))


def ngrams(toks, n):
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def log_odds(df, docs, prior_scale=0.01):
    """z-scores of the log-odds ratio CARGO vs TONNAGE with an informative Dirichlet prior."""
    a, b = CLASSES
    total = {g: df[a][g] + df[b][g] for g in set(df[a]) | set(df[b])}
    norm = sum(total.values())
    alpha0 = prior_scale * norm
    out = {}
    for g, t in total.items():
        alpha = alpha0 * t / norm
        ya, yb = df[a][g], df[b][g]
        da = math.log((ya + alpha) / (docs[a] + alpha0 - ya - alpha))
        db = math.log((yb + alpha) / (docs[b] + alpha0 - yb - alpha))
        out[g] = (da - db) / math.sqrt(1 / (ya + alpha) + 1 / (yb + alpha))
    return out


def load_sample(src, per_class):
    """(category, sender, domain, text) rows: the same per_class messages of each class every run."""
    rows = []
    for c in CLASSES:   # lowest hashes of the id
        rows += duckdb.execute(f"SELECT category, sender, domain, text FROM read_parquet({lit(src)}) "
                               f"WHERE category = {lit(c)} ORDER BY hash(id) LIMIT {per_class}").fetchall()
    return rows


def distinctive(toks, docs, n, min_df=50, min_senders=30, min_domains=10):
    """n-grams that pass the filters as [(gram, z, share of CARGO, share of TONNAGE)], most CARGO first.

    toks: [(category, sender, domain, tokens)], docs: messages per class."""
    df = {c: Counter() for c in CLASSES}
    for cat, _, _, t in toks:
        df[cat].update(ngrams(t, n))
    cand = {g for g in set(df["CARGO"]) | set(df["TONNAGE"]) if df["CARGO"][g] + df["TONNAGE"][g] >= min_df}
    senders, domains = defaultdict(set), defaultdict(set)
    for cat, sender, domain, t in toks:
        for g in ngrams(t, n) & cand:
            senders[g].add(sender)
            domains[g].add(domain)
    shown = [g for g in cand if len(senders[g]) >= min_senders and len(domains[g]) >= min_domains]
    z = log_odds(df, docs)
    return sorted(((g, z[g], df["CARGO"][g] / docs["CARGO"], df["TONNAGE"][g] / docs["TONNAGE"]) for g in shown),
                  key=lambda r: -r[1])


def structure(rows):
    """Per-message shape: lines, characters, share of digits and of capital letters."""
    stats = defaultdict(list)
    for cat, _, _, text in rows:
        letters = sum(ch.isalpha() for ch in text) or 1
        stats[cat].append((text.count("\n") + 1, len(text), sum(ch.isdigit() for ch in text) / max(len(text), 1),
                           sum(ch.isupper() for ch in text) / letters))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--per-class", type=int, default=50_000, help="messages sampled per class")
    ap.add_argument("--top", type=int, default=40, help="n-grams shown per class and n")
    ap.add_argument("--min-df", type=int, default=50, help="minimum messages an n-gram must occur in")
    ap.add_argument("--min-senders", type=int, default=30)
    ap.add_argument("--min-domains", type=int, default=10)
    a = ap.parse_args()

    rows = load_sample(a.data / "clean" / "messages.parquet", a.per_class)
    docs = Counter(r[0] for r in rows)
    print(f"{docs['CARGO']:,} CARGO and {docs['TONNAGE']:,} TONNAGE messages; n-grams shown only if in "
          f">= {a.min_df} messages from >= {a.min_senders} senders and >= {a.min_domains} domains")

    print("\n== Shape per message (p50 / p90)")
    for cat, vals in structure(rows).items():
        cols = list(zip(*vals))
        q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
        print(f"  {cat:<8} lines {q(cols[0], .5)} / {q(cols[0], .9)}   characters {q(cols[1], .5)} / {q(cols[1], .9)}"
              f"   digits {100 * q(cols[2], .5):.0f}% / {100 * q(cols[2], .9):.0f}%"
              f"   capitals {100 * q(cols[3], .5):.0f}% / {100 * q(cols[3], .9):.0f}%")

    toks = [(cat, sender, domain, tokens(text)) for cat, sender, domain, text in rows]
    for n in (1, 2, 3):
        ranked = distinctive(toks, docs, n, a.min_df, a.min_senders, a.min_domains)
        print(f"\n== [names] {n}-grams ({len(ranked):,} pass the filters)   z, % of CARGO / % of TONNAGE messages")
        for label, picks in (("CARGO", ranked[:a.top]), ("TONNAGE", ranked[::-1][:a.top])):
            print(f"  -- most {label}")
            for g, z, sc, st in picks:
                print(f"    {z:>7.1f}  {100 * sc:5.1f}% / {100 * st:5.1f}%  {g}")


if __name__ == "__main__":
    main()
