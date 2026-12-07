#!/usr/bin/env python3
"""Exploratory statistics for the report (sections 4.3 and 4.4): categories over time, lengths,
fields, values and trade terms. Prints aggregates only.

    python scripts/eda_fields.py | tee /cluster/projects/ShipBrokerLLM/data/eda_fields.txt
    python scripts/eda_fields.py --sample 20000                  # quick trial run
    python scripts/eda_fields.py --tokenizer Qwen/Qwen2.5-0.5B-Instruct   # also tokens per term

Reads <data>/clean/messages_all.parquet (every category and every copy, clean_raw.py --all)
for the category shares, and <data>/clean/messages.parquet (the cleaned CARGO/TONNAGE set,
one row per distinct text, clean_raw.py) for everything else.

  categories  usable rows per month and per medium by category; the cleaned set per month
  lengths     cleaned (and raw) length by medium and category
  fields      items per message, and the share of items with each field, by category
  values      dry-bulk size classes from VesselDWT, cargo quantities, commodity groups, laycan
              and open windows; [names] lists of the most common commodities, vessel segments,
              areas and ports
  terms       the glossaries (glossaries/*.tsv) matched as whole words in the cleaned texts

Value lists in [names] sections show only values given by at least --min-senders senders, cut
to 40 characters. They should be commodities, ports and regions, but read them before you share.
Category, medium and department values are shown only when they have at least 100 rows.
"""
import argparse, datetime as dt, json, multiprocessing as mp, os, pathlib, re, sys
from collections import Counter, defaultdict

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "llm"))
from common import strip_nulls                       # noqa: E402  (scripts/llm)
from profile_raw import DATA, lit                    # noqa: E402

GLOSSARIES = pathlib.Path(__file__).resolve().parent.parent / "glossaries"
CATS = ["TONNAGE", "CARGO", "OTHER", "TONNAGE_LIST", "TONNAGE_AND_CARGO", "CARGO_LIST"]
MIN_ROWS = 100                                       # smaller category / medium / department values are hidden
FIELD_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,40}")
INF = float("inf")

DWT_CLASSES = [(10_000, "under 10k"), (40_000, "Handysize 10-40k"), (50_000, "Handymax 40-50k"),
               (60_000, "Supramax 50-60k"), (67_000, "Ultramax 60-67k"), (80_000, "Panamax 67-80k"),
               (100_000, "Kamsarmax/post-Panamax 80-100k"), (150_000, "Babycape 100-150k"),
               (220_000, "Capesize 150-220k"), (INF, "VLOC 220k+")]
QTY_CLASSES = [(10_000, "under 10k"), (25_000, "10-25k"), (40_000, "25-40k"), (60_000, "40-60k"),
               (80_000, "60-80k"), (100_000, "80-100k"), (150_000, "100-150k"), (INF, "150k+")]
WINDOW_DAYS = [(0, "end before start"), (1, "0 (one day)"), (4, "1-3"), (8, "4-7"), (15, "8-14"),
               (31, "15-30"), (INF, "over 30")]
LEAD_DAYS = [(0, "before the message"), (8, "0-7"), (15, "8-14"), (31, "15-30"), (61, "31-60"), (INF, "over 60")]

# First match wins, checked as whole words in the lower-cased value.
COMMODITY_GROUPS = [
    ("not specified", r"^(?:tba|tbc|tbn|any|various|options?|n/?a|unknown)$"),
    ("forest products", r"wood ?pellets?|wood ?chips?|woodchips?|logs?|lumber|timber|pulp|paper|sawn \w+"),
    ("coal and coke", r"coal|coke|petcoke|pet ?coke|anthracite"),
    ("fertilisers", r"fert\w*|urea|potash|mop|sop|phosphates?|phosrock|dap|map|npk|tsp|sulphur|sulfur|ammonium \w+"),
    ("grain and agri", r"grains?|wheat|corn|maize|soya|soybeans?|sbm|barley|rice|sugar|ddgs|meal|sorghum|"
                       r"rapeseed|canola|oats|beans|peas|pulses|agri\w*|feed|hss"),
    ("steel and metals", r"steels?|coils?|hrc|crc|pipes?|billets?|scrap|hms|rebars?|beams?|slabs?|wire ?rods?|"
                         r"plates?|ingots?|aluminium|aluminum|copper|zinc|pig ?iron|dri|hbi"),
    ("minerals and construction", r"bauxite|alumina|clinker|cement|gypsum|limestone|salt|sand|aggregates?|"
                                  r"manganese|nickel|chrome|chromite|quartz|slag|dolomite|feldspar|kaolin|"
                                  r"ilmenite|zircon|silica|rock|stones?|minerals?|concentrates?"),
    ("iron ore", r"iron ore|ores?|iof|pellets?|fines|lump|magnetite|hematite"),
    ("project and general", r"projects?|general|breakbulk|heavy ?lifts?|equipment|containers?|bags?|bagged"),
    ("oil, gas and chemicals", r"crude|cpp|dpp|products|naphtha|gasoil|gasoline|mogas|diesel|ulsd|fuel|\w*sfo|vgo|"
                               r"jet|kero\w*|chems?|chemicals?|methanol|meg|caustic soda|lpg|lng|propane|butane|"
                               r"ethane|ethylene|propylene|ammonia|oils?|condensate|wti|urals|cpc blend|arab \w+"),
]
COMMODITY_RE = [(g, re.compile(rf"\b(?:{p})\b")) for g, p in COMMODITY_GROUPS]

# [names] lists: (field, fallback if the first is never filled in), per category
LIST_FIELDS = {"CARGO": [("Commodity", None), ("VesselSegment", None), ("Type", None),
                         ("LoadingAreaClean", "LoadingArea"), ("DischargingAreaClean", "DischargingArea")],
               "TONNAGE": [("Commodity", None), ("Type", None),
                           ("OpenPortClean", "OpenPort"), ("OpenLocationClean", "OpenLocation")]}

# Single-word glossary terms that are ordinary English words and would swamp the counts
STOP = set("a an and any are as at be by for from in is it no not of off on or out per the to up via with all".split())


# ------------------------------------------------------------------ helpers ---
def section(title):
    print(f"\n== {title}", flush=True)


def share(k, n):
    return f"{100 * k / n:5.1f}%" if n else "    -"


def quantiles(x, ps=(50, 90, 99)):
    x = np.asarray(x, dtype=float)
    return [f"{np.percentile(x, p):,.0f}" for p in ps] if len(x) else ["-"] * len(ps)


def bucket(x, classes):
    for upper, label in classes:
        if x < upper:
            return label
    return classes[-1][1]


def print_classes(title, xs, classes, total=None, unit=""):
    """Counts per class, in the order of the classes, plus p10 / median / p90."""
    c = Counter(bucket(x, classes) for x in xs)
    n = len(xs)
    print(f"  {title}: {n:,} values" + (f" ({share(n, total).strip()} of {total:,})" if total else ""))
    if not n:
        return
    for _, label in classes:
        print(f"    {label:<32} {c[label]:>9,} {share(c[label], n)}")
    p10, p50, p90 = np.percentile(xs, [10, 50, 90])
    print(f"    p10 / median / p90: {p10:,.0f} / {p50:,.0f} / {p90:,.0f}{unit}")


def safe_label(value, counts):
    """Category / medium / department values: shown only when common, else grouped (never echo rare strings)."""
    return value if isinstance(value, str) and counts.get(value, 0) >= MIN_ROWS else "(rare or missing)"


def items_of(parsed):
    """parsed_result -> list of item dicts; None if it is not valid JSON."""
    try:
        x = json.loads(parsed) if parsed else []
    except (TypeError, ValueError):
        return None
    x = strip_nulls(x)
    if isinstance(x, dict):
        return [x]
    return [i for i in x if isinstance(i, dict)] if isinstance(x, list) else []


def present(v):
    if isinstance(v, str):
        return bool(v.strip())
    return v is not None and not (isinstance(v, (list, dict)) and not v)


NUM = re.compile(r"(\d{1,3}(?:[,.\s]\d{3})+|\d+(?:\.\d+)?)\s*([kK])?")


def number(v):
    """First number in a value: 82,000 / 82.000 / 82k / 82.5k / 82000; dicts via Amount."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        for k in ("Amount", "amount", "Value", "value", "Quantity"):
            if k in v:
                return number(v[k])
        return None
    m = NUM.search(str(v))
    if not m:
        return None
    g = m.group(1)
    x = float(re.sub(r"\D", "", g)) if re.fullmatch(r"\d{1,3}(?:[,.\s]\d{3})+", g) else float(g)
    return x * 1000 if m.group(2) else x


def day(v):
    try:
        return dt.date.fromisoformat(str(v).strip()[:10])
    except ValueError:
        return None


def as_text(v):
    if isinstance(v, dict):
        v = " / ".join(str(x) for x in v.values() if present(x))
    elif isinstance(v, list):
        v = " / ".join(str(x) for x in v[:3] if present(x))
    return re.sub(r"\s+", " ", str(v)).strip().upper()[:40]


def commodity_group(v):
    s = as_text(v).lower()
    for group, rx in COMMODITY_RE:
        if rx.search(s):
            return group
    return "other"


# --------------------------------------------------------------- sections ---
def categories(con, all_path, final_path):
    d = con.execute(f"""
        SELECT strftime(try_cast(created_at AS TIMESTAMP), '%Y-%m') AS month, medium, department, category,
               count(*) AS n
        FROM read_parquet({lit(all_path)}) GROUP BY ALL""").df()
    for col in ("category", "medium", "department"):
        counts = d.groupby(col, dropna=False).n.sum().to_dict()
        d[col] = d[col].map(lambda v, c=counts: safe_label(v, c))
    order = [c for c in CATS if c in set(d.category)] + sorted(set(d.category) - set(CATS))

    def table(index, title):
        section(title)
        t = d.pivot_table(index=index, columns="category", values="n", aggfunc="sum", fill_value=0)
        t = t[[c for c in order if c in t.columns]]
        out = (100 * t.div(t.sum(axis=1), axis=0)).round(1)
        out.insert(0, "rows", t.sum(axis=1))
        print(out.to_string())

    print(f"\nmessages_all.parquet: {int(d.n.sum()):,} rows")
    table("month", "Usable rows per month by category (% of the month's rows)")
    table("medium", "Usable rows per medium by category (% of the medium's rows)")
    table("department", "Usable rows per department by category (% of the department's rows)")

    f = con.execute(f"""
        SELECT strftime(try_cast(created_at AS TIMESTAMP), '%Y-%m') AS month, medium, category, count(*) AS n
        FROM read_parquet({lit(final_path)}) GROUP BY ALL""").df()
    counts = f.groupby("medium", dropna=False).n.sum().to_dict()
    f["medium"] = f.medium.map(lambda v: safe_label(v, counts))
    section("Cleaned CARGO/TONNAGE set per month: messages, CARGO share and medium shares (%)")
    t = f.pivot_table(index="month", columns="category", values="n", aggfunc="sum", fill_value=0)
    m = f.pivot_table(index="month", columns="medium", values="n", aggfunc="sum", fill_value=0)
    out = pd.DataFrame({"messages": t.sum(axis=1), "CARGO %": (100 * t.get("CARGO", 0) / t.sum(axis=1)).round(1)})
    out = out.join((100 * m.div(m.sum(axis=1), axis=0)).round(1).add_suffix(" %"))
    print(out.to_string())


def load(con, path, sample):
    cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({lit(path)})").fetchall()}
    raw = "raw_chars" if "raw_chars" in cols else "NULL::BIGINT AS raw_chars"
    pick = f"USING SAMPLE reservoir({int(sample)} ROWS) REPEATABLE (0)" if sample else ""
    df = con.execute(f"""
        SELECT category, medium, department, coalesce(sender, '?') AS sender,
               try_cast(try_cast(created_at AS TIMESTAMP) AS DATE) AS sent,
               n_chars, {raw}, text, parsed_result
        FROM read_parquet({lit(path)}) {pick}""").df()
    for col in ("category", "medium", "department"):
        counts = df[col].value_counts(dropna=False).to_dict()
        df[col] = df[col].map(lambda v, c=counts: safe_label(v, c))
    df["sent"] = [None if pd.isna(x) else x.date() for x in pd.to_datetime(df.sent, errors="coerce")]
    print(f"\nmessages.parquet: {len(df):,} messages" + (" (sample)" if sample else ""))
    return df


def lengths(df):
    section("Length in characters, cleaned set: messages, then median / p90 / p99 of the cleaned text"
            + ("" if df.raw_chars.isna().all() else ", then the raw median"))
    has_raw = not df.raw_chars.isna().all()
    rows = [("all", df)] + [(f"medium {k}", g) for k, g in df.groupby("medium")] \
        + [(f"category {k}", g) for k, g in df.groupby("category")] \
        + [(f"{a} / {b}", g) for (a, b), g in df.groupby(["medium", "category"])]
    for name, g in rows:
        q = " / ".join(quantiles(g.n_chars))
        r = f"   raw median {np.nanmedian(g.raw_chars):,.0f}" if has_raw else ""
        print(f"  {name:<34} {len(g):>9,}   {q}{r}")


def fields(df):
    for cat in ("CARGO", "TONNAGE"):
        sub = df[df.category == cat]
        valid = sub["items"].dropna()
        counts = valid.map(len).to_numpy()
        fill, hidden, n_items, other_kind, per_item = Counter(), 0, 0, 0, []
        for its in valid:
            for it in its:
                n_items += 1
                keys = [k for k, v in it.items() if present(v)]
                fill.update(keys)
                per_item.append(len(keys))
                other_kind += ("Size" in it) != (cat == "CARGO")      # the kind rule of build_sft_data.py
        section(f"Fields, {cat} messages")
        print(f"  messages {len(sub):,}; parsed_result not valid JSON {share(len(sub) - len(valid), len(sub))}")
        if not len(counts):
            continue
        print(f"  items {n_items:,}; per message median {np.median(counts):.0f}, p95 {np.percentile(counts, 95):.0f},"
              f" max {counts.max()}; messages with 0 items {share((counts == 0).sum(), len(counts))},"
              f" with 2+ items {share((counts > 1).sum(), len(counts))}")
        print(f"  fields filled in per item: median {np.median(per_item):.0f}, p90 {np.percentile(per_item, 90):.0f}")
        print(f"  items that look like the other kind (Size present or missing): {share(other_kind, n_items)}")
        print("  share of items with the field (fields in at least 0.5% of the items):")
        for k, c in fill.most_common():
            if c / n_items < 0.005:
                break
            if FIELD_NAME.fullmatch(k):
                print(f"    {k:<28} {share(c, n_items)}")
            else:
                hidden += 1
        rare = sum(1 for k, c in fill.items() if c / n_items < 0.005)
        print(f"  ({rare} rarer field names not shown" + (f"; {hidden} odd names hidden)" if hidden else ")"))


def values(df, min_senders, top):
    dwt, qty, comm = [], [], {"CARGO": Counter(), "TONNAGE": Counter()}
    n_items = Counter()
    dwt_missing = dwt_bad = qty_bad = 0
    win = defaultdict(list)
    lists = {c: {f: Counter() for pair in LIST_FIELDS[c] for f in pair if f} for c in LIST_FIELDS}
    senders = {c: {f: defaultdict(set) for f in lists[c]} for c in LIST_FIELDS}

    for cat, sender, sent, its in zip(df.category, df.sender, df.sent, df["items"]):
        if cat not in LIST_FIELDS or not its:
            continue
        for it in its:
            n_items[cat] += 1
            if cat == "TONNAGE":
                if not present(it.get("VesselDWT")):
                    dwt_missing += 1
                else:
                    x = number(it["VesselDWT"])
                    x = x * 1000 if x is not None and x < 1000 else x        # "82" = 82k
                    if x is None or not 1000 <= x <= 600_000:
                        dwt_bad += 1
                    else:
                        dwt.append(x)
                start, end = day(it.get("OpenStartDate")), day(it.get("OpenEndDate"))
                prefix = "open"
            else:
                src = it.get("SizeClean") if present(it.get("SizeClean")) else it.get("Size")
                if present(src):
                    x = number(src)
                    if x is None or not 100 <= x <= 1_000_000:
                        qty_bad += 1
                    else:
                        qty.append(x)
                start, end = day(it.get("LaycanStartDate")), day(it.get("LaycanEndDate"))
                prefix = "laycan"
            if start and end:
                win[f"{prefix} window"].append((end - start).days)
            if start and sent:
                win[f"{prefix} lead"].append((start - sent).days)
            if present(it.get("Commodity")):
                comm[cat][commodity_group(it["Commodity"])] += 1
            for f in lists[cat]:
                if present(it.get(f)):
                    v = as_text(it[f])
                    lists[cat][f][v] += 1
                    senders[cat][f][v].add(sender)

    section("Values: vessel size and cargo quantity")
    print_classes("VesselDWT of tonnage items, approximate dry-bulk classes", dwt, DWT_CLASSES, n_items["TONNAGE"], " dwt")
    print(f"    (no VesselDWT {dwt_missing:,}; not a number or outside 1k-600k {dwt_bad:,})")
    print_classes("Quantity of cargo items (SizeClean, else Size), metric tons or as written", qty, QTY_CLASSES,
                  n_items["CARGO"])
    print(f"    (not a number or outside 100-1M {qty_bad:,})")

    section("Values: commodity groups (keyword rules; share of the items with a Commodity)")
    for cat in ("CARGO", "TONNAGE"):
        n = sum(comm[cat].values())
        print(f"  {cat}: {n:,} items with a Commodity ({share(n, n_items[cat]).strip()} of the items)")
        for g, k in comm[cat].most_common():
            print(f"    {g:<28} {k:>9,} {share(k, n)}")

    section("Values: windows and lead times in days")
    for key, label in [("laycan window", "Laycan window (LaycanEndDate - LaycanStartDate)"),
                       ("open window", "Open window (OpenEndDate - OpenStartDate)")]:
        print_classes(label, win[key], WINDOW_DAYS, unit=" days")
    for key, label in [("laycan lead", "Laycan start after the message was sent"),
                       ("open lead", "Open start after the message was sent")]:
        print_classes(label, win[key], LEAD_DAYS, unit=" days")

    section(f"[names] Most common values (only values from at least {min_senders} senders; read before sharing)")
    for cat in LIST_FIELDS:
        for first, fallback in LIST_FIELDS[cat]:
            f = first if lists[cat][first] or not fallback else fallback
            c, s = lists[cat][f], senders[cat][f]
            n = sum(c.values())
            shown = [(v, k) for v, k in c.most_common() if len(s[v]) >= min_senders][:top]
            print(f"\n  {cat} {f}: {n:,} items with the field, {len(c):,} distinct values,"
                  f" {sum(1 for v in c if len(s[v]) >= min_senders):,} from {min_senders}+ senders")
            for v, k in shown:
                print(f"    {v:<40} {share(k, n)}  {len(s[v]):>5,} senders")
            if shown:
                print(f"    (the values shown cover {share(sum(k for _, k in shown), n).strip()} of the items)")


# ------------------------------------------------------------------- terms ---
SPLIT = re.compile(r"[\s,;:()\[\]{}\"<>|]+")


def tokens(s):
    return [t for t in (w.strip(".!?'*-") for w in SPLIT.split(s.lower())) if t]


def glossary():
    """{token tuple: (display form, sources)} and the number of entries per file."""
    terms, entries = {}, {}
    for f in sorted(GLOSSARIES.glob("*.tsv")):
        n = 0
        for line in f.read_text(encoding="utf-8").splitlines()[1:]:
            term = line.split("\t", 1)[0].strip()
            if not term:
                continue
            n += 1
            key = tuple(tokens(re.sub(r"\(.*?\)", " ", term)))
            if not key or len(key) > 6 or (len(key) == 1 and (key[0] in STOP or len(key[0]) < 2)):
                continue
            shown, src = terms.get(key, (term, set()))
            src.add(f.stem.replace("_glossary", ""))
            terms[key] = (shown, src)
        entries[f.stem] = n
    return terms, entries


_TERMS, _FIRST, _MAXN = set(), set(), 1


def _init(terms, first, maxn):
    global _TERMS, _FIRST, _MAXN
    _TERMS, _FIRST, _MAXN = terms, first, maxn


def _match(texts):
    out = []
    for text in texts:
        tok = tokens(text or "")[:20_000]
        found = {(t,) for t in tok if (t,) in _TERMS}
        for i, t in enumerate(tok):
            if t in _FIRST:
                for n in range(2, _MAXN + 1):
                    g = tuple(tok[i:i + n])
                    if len(g) == n and g in _TERMS:
                        found.add(g)
        out.append(found)
    return out


def terms_section(df, top, tokenizer):
    terms, entries = glossary()
    section("Glossaries")
    for name, n in entries.items():
        print(f"  {name:<28} {n:>6,} entries")
    print(f"  {'distinct terms matched on':<28} {len(terms):>6,} (case and punctuation folded; one-word"
          f" English stop words and parenthesised expansions left out)")

    keys = set(terms)
    first = {k[0] for k in keys if len(k) > 1}
    maxn = max(len(k) for k in keys)
    texts = df.text.tolist()
    chunks = [texts[i:i + 2000] for i in range(0, len(texts), 2000)]
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    with mp.get_context("spawn").Pool(cpus, initializer=_init, initargs=(keys, first, maxn)) as pool:
        found = [s for part in pool.imap(_match, chunks) for s in part]

    n = len(found)
    df_found = pd.Series([len(s) for s in found], index=df.index)
    freq = Counter(k for s in found for k in s)
    section("Glossary terms in the cleaned texts (whole words, any case)")
    print(f"  messages with at least one term: {share((df_found > 0).sum(), n).strip()} of {n:,}")
    print(f"  distinct terms per message: median {df_found.median():.0f}, p90 {df_found.quantile(.9):.0f}")
    print(f"  distinct terms that occur at all: {len(freq):,} of {len(terms):,};"
          f" in at least 1% of the messages: {sum(1 for c in freq.values() if c >= n / 100):,}")
    for col in ("category", "medium"):
        for k, idx in df.groupby(col).groups.items():
            print(f"  {col} {k:<24} at least one term {share((df_found[idx] > 0).sum(), len(idx))},"
                  f" median {df_found[idx].median():.0f} per message")
    by_src = Counter(src for s in found for src in {x for k in s for x in terms[k][1]})
    for src, c in sorted(by_src.items()):
        print(f"  messages with a term from {src:<10} {share(c, n)}")

    tok = None
    if tokenizer:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(tokenizer)
        except Exception as e:                       # noqa: BLE001 - optional extra
            print(f"  (tokenizer {tokenizer} not loaded: {type(e).__name__}; token counts skipped)")
    abbrev = Counter({k: c for k, c in freq.items() if terms[k][1] & {"baltic", "shipping"}})
    for title, counts in [(f"The {top} most frequent glossary terms", freq),
                          (f"The {top} most frequent abbreviations (terms in the Baltic or shipping glossary)", abbrev)]:
        section(f"{title} (share of messages that use them)")
        print(f"  {'term':<24} {'messages':>9}  {'glossaries':<26}" + ("tokens (lower / as listed)" if tok else ""))
        for k, c in counts.most_common(top):
            shown, src = terms[k]
            extra = ""
            if tok:
                lo = len(tok.encode(" " + " ".join(k), add_special_tokens=False))
                up = len(tok.encode(" " + shown, add_special_tokens=False))
                extra = f"{lo} / {up}"
            print(f"  {shown[:24]:<24} {share(c, n):>9}  {', '.join(sorted(src)):<26}{extra}")
    if tok:
        occ = [(k, c) for k, c in freq.items()]
        per_term = sum(c * len(tok.encode(" " + " ".join(k), add_special_tokens=False)) for k, c in occ)
        words = sum(c * len(k) for k, c in occ)
        print(f"  over every term occurrence: {per_term / words:.2f} tokens per word of a glossary term")
        sample = df.text.sample(min(2000, n), random_state=0).tolist()
        w = sum(len(t.split()) for t in sample)
        print(f"  for comparison, the cleaned texts overall: "
              f"{sum(len(tok.encode(t, add_special_tokens=False)) for t in sample) / max(w, 1):.2f} tokens per word")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--sample", type=int, help="use only this many messages of the cleaned set (trial run)")
    ap.add_argument("--min-senders", type=int, default=20, help="value lists: values from at least this many senders")
    ap.add_argument("--top", type=int, default=25, help="length of the value and term lists")
    ap.add_argument("--tokenizer", help="e.g. Qwen/Qwen2.5-0.5B-Instruct: how many tokens the top terms take")
    a = ap.parse_args()

    con = duckdb.connect()
    clean = a.data / "clean"
    categories(con, clean / "messages_all.parquet", clean / "messages.parquet")
    df = load(con, clean / "messages.parquet", a.sample)
    lengths(df)
    df["items"] = df.parsed_result.map(items_of)
    fields(df)
    values(df, a.min_senders, a.top)
    terms_section(df, a.top, a.tokenizer)


if __name__ == "__main__":
    main()
