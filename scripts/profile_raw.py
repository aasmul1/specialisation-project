#!/usr/bin/env python3
"""Convert the raw Fearnleys CSV export to Parquet, then print a profile of it that
holds only numbers - never values from the messages - so the output can be shared.

    python scripts/profile_raw.py                              # convert (first run) + profile
    python scripts/profile_raw.py --show-values medium source  # also value counts for those columns

Reads  <data>/raw/*.csv
Writes <data>/parquet/<name>.parquet (every column as text) + <name>.rejects.json
       (default <data>: /cluster/projects/ShipBrokerLLM/data)

--show-values prints real values: read the output before you paste it anywhere.
Run it in a CPU job, not on a login node (14 GB of CSV):
  srun --account=share-ie-idi --partition=CPUQ --cpus-per-task=8 --mem=64G --time=02:00:00 --pty bash
"""
import argparse, json, os, pathlib, time
import duckdb

DATA = pathlib.Path("/cluster/projects/ShipBrokerLLM/data")
# E-mail bodies can be long (HTML, inline images); DuckDB's default line limit is 2 MB
CSV_OPTS = ("all_varchar = true, max_line_size = 50000000, buffer_size = 100000000, "
            "store_rejects = true, rejects_table = 'rej', rejects_scan = 'rej_scan'")
TEXT_MIN_P95 = 200      # columns with a longer 95th-percentile length get the e-mail text checks


def lit(s):
    return "'" + str(s).replace("'", "''") + "'"


def ident(c):
    return '"' + c.replace('"', '""') + '"'


def safe_error(e):
    """First line only: DuckDB's CSV errors go on to quote the offending line."""
    return str(e).splitlines()[0][:200] + "  (rest of the message hidden, it may quote data)"


def connect(tmp):
    con = duckdb.connect()
    con.execute(f"SET threads = {int(os.environ.get('SLURM_CPUS_PER_TASK', 4))}")
    if "SLURM_MEM_PER_NODE" in os.environ:                       # MB, set by --mem
        con.execute(f"SET memory_limit = '{int(os.environ['SLURM_MEM_PER_NODE']) * 8 // 10}MB'")
    con.execute(f"SET temp_directory = {lit(tmp)}")
    con.execute("SET preserve_insertion_order = false")
    return con


def messages_view(con, pq):
    """View m over every <pq>/*.parquet, plus __file = the part it came from."""
    parts = sorted(pq.glob("*.parquet"))
    if not parts:
        raise SystemExit(f"no parquet files in {pq} - run scripts/profile_raw.py first")
    con.execute("CREATE VIEW m AS " + " UNION ALL BY NAME ".join(
        f"SELECT *, {lit(p.stem)} AS __file FROM read_parquet({lit(p)})" for p in parts))
    return parts


def sniff(con, f):
    """The file's CSV dialect and column names, or None if DuckDB cannot detect them."""
    try:
        d, q, esc, header, cols = con.execute(
            f"SELECT Delimiter, Quote, Escape, HasHeader, Columns "
            f"FROM sniff_csv({lit(f)}, max_line_size = 50000000)").fetchone()
    except duckdb.Error as e:
        print(f"  sniff failed: {safe_error(e)}")
        return None
    names = [c["name"] for c in cols]
    print(f"  delimiter {d!r}, quote {q!r}, escape {esc!r}, header {header}, {len(names)} columns")
    blank = lambda s: "" if s == "(empty)" else s
    return {"delim": d, "quote": blank(q), "escape": blank(esc), "header": header, "names": names}


def convert(con, f, out, dialect):
    """dialect=None: let DuckDB detect it; otherwise read with that file's dialect
    (for a file whose own detection failed, e.g. on a broken line)."""
    tmp = out.with_suffix(".parquet.part")
    con.execute("DROP TABLE IF EXISTS rej; DROP TABLE IF EXISTS rej_scan")
    opts = CSV_OPTS
    if dialect:
        cols = ", ".join(f"{lit(c)}: 'VARCHAR'" for c in dialect["names"])
        opts += (f", auto_detect = false, delim = {lit(dialect['delim'])}, quote = {lit(dialect['quote'])}, "
                 f"escape = {lit(dialect['escape'])}, header = {str(dialect['header']).lower()}, "
                 f"columns = {{{cols}}}")
    t = time.time()
    con.execute(f"COPY (SELECT * FROM read_csv({lit(f)}, {opts})) "
                f"TO {lit(tmp)} (FORMAT parquet, COMPRESSION zstd)")
    rejects = dict(con.execute("SELECT error_type::VARCHAR, count(*) FROM rej GROUP BY 1").fetchall())
    tmp.rename(out)
    out.with_suffix(".rejects.json").write_text(json.dumps(rejects))
    print(f"  converted in {time.time() - t:.0f} s, {out.stat().st_size / 1e9:.1f} GB parquet")


def pct(k, n):
    return f"{k:>12,} ({100 * k / n:5.1f}%)" if n else f"{k:>12,}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--reconvert", action="store_true", help="convert again even if the parquet exists")
    ap.add_argument("--show-values", nargs="+", default=[], metavar="COL",
                    help="print the 30 most common values of these columns (real values!)")
    a = ap.parse_args()
    os.umask(0o007)                                  # new files: project group only
    raw, pq = a.data / "raw", a.data / "parquet"
    pq.mkdir(exist_ok=True)
    (pq / ".tmp").mkdir(exist_ok=True)
    con = connect(pq / ".tmp")

    csvs = sorted(raw.glob("*.csv"))
    if not csvs:
        raise SystemExit(f"no CSV files in {raw}")
    print("== Files")
    dialects = {}
    for f in csvs:
        print(f"{f.name}  {f.stat().st_size / 1e9:.1f} GB")
        dialects[f] = sniff(con, f)
    fallback = next((d for d in dialects.values() if d), None)
    for f in csvs:
        out = pq / (f.stem + ".parquet")
        if a.reconvert or not out.exists():
            print(f"converting {f.name}" + ("" if dialects[f] or not fallback else
                  " with the dialect and columns detected in another file"))
            try:
                convert(con, f, out, None if dialects[f] else fallback)
            except duckdb.Error as e:
                print(f"  conversion failed: {safe_error(e)}")
    headers = {f.name: d["names"] for f, d in dialects.items() if d}
    first = fallback["names"] if fallback else None
    for name, h in headers.items():
        if h != first:
            extra, missing = sorted(set(h) - set(first)), sorted(set(first) - set(h))
            print(f"!! {name} has other columns than {csvs[0].name}: +{extra} -{missing}")
    if first:
        print(f"columns: {', '.join(first)}")

    parts = messages_view(con, pq)
    n = con.execute("SELECT count(*) FROM m").fetchone()[0]

    print("\n== Rows")
    for p in parts:
        k = con.execute(f"SELECT count(*) FROM m WHERE __file = {lit(p.stem)}").fetchone()[0]
        rejects = json.loads(p.with_suffix(".rejects.json").read_text()) \
            if p.with_suffix(".rejects.json").exists() else {}
        rej = ", ".join(f"{t}: {c:,}" for t, c in rejects.items()) or "none"
        print(f"{p.stem:<20} {k:>12,} rows   rejected lines: {rej}")
    print(f"{'total':<20} {n:>12,} rows")

    cols = [r[0] for r in con.execute("DESCRIBE m").fetchall() if r[0] != "__file"]
    all_cols = ", ".join(ident(c) for c in cols)
    dup, cross = con.execute(f"""
        WITH h AS (SELECT hash({all_cols}) AS h, __file FROM m)
        SELECT (SELECT count(*) - count(DISTINCT h) FROM h),
               (SELECT count(*) FROM (SELECT h FROM h GROUP BY h HAVING count(DISTINCT __file) > 1))
    """).fetchone()
    print(f"exact duplicate rows: {pct(dup, n)}   distinct rows found in more than one file: {cross:,}")

    print("\n== Columns  (length = characters; distinct is approximate)")
    print(f"{'column':<24} {'null':>20} {'empty':>20} {'distinct':>12}   length min / p50 / p95 / p99 / max")
    text_cols, time_cols = [], []
    for c in cols:
        q = ident(c)
        nul, empty, distinct, lmin, lq, lmax, ts, num = con.execute(f"""
            SELECT count(*) FILTER ({q} IS NULL), count(*) FILTER (trim({q}) = ''),
                   approx_count_distinct({q}), min(length({q})),
                   quantile_disc(length({q}), [0.5, 0.95, 0.99]), max(length({q})),
                   count(*) FILTER (try_cast({q} AS TIMESTAMP) IS NOT NULL),
                   count(*) FILTER (try_cast({q} AS DOUBLE) IS NOT NULL)
            FROM m""").fetchone()
        lq = lq or [None] * 3
        print(f"{c[:24]:<24} {pct(nul, n)} {pct(empty, n)} {distinct:>12,}   "
              f"{lmin} / {lq[0]} / {lq[1]} / {lq[2]} / {lmax}")
        filled = n - nul - empty
        kinds = []
        if filled and ts / filled > 0.9:
            kinds.append(f"timestamp ({100 * ts / filled:.0f}%)")
            time_cols.append(c)
        elif filled and num / filled > 0.9:
            kinds.append(f"number ({100 * num / filled:.0f}%)")
        if lq[1] and lq[1] >= TEXT_MIN_P95:
            kinds.append("long text")
            text_cols.append(c)
        elif lq[2] is not None and lq[2] <= 200 and distinct > 1:
            top10 = con.execute(f"""SELECT sum(k) FROM (SELECT count(*) k FROM m WHERE {q} IS NOT NULL
                                    GROUP BY {q} ORDER BY k DESC LIMIT 10)""").fetchone()[0] or 0
            kinds.append(f"10 most common values cover {100 * top10 / n:.1f}% of rows")
        if kinds:
            print(f"{'':<24} -> {'; '.join(kinds)}")

    for c in time_cols:
        q = f"try_cast({ident(c)} AS TIMESTAMP)"
        lo, hi = con.execute(f"SELECT min({q}), max({q}) FROM m").fetchone()
        print(f"\n== {c}: {lo} .. {hi}   (rows per month)")
        months = con.execute(f"""SELECT strftime(date_trunc('month', {q}), '%Y-%m') mo, count(*)
                                 FROM m WHERE {q} IS NOT NULL GROUP BY 1 ORDER BY 1""").fetchall()
        for i in range(0, len(months), 6):
            print("  " + "   ".join(f"{mo} {k:>9,}" for mo, k in months[i:i + 6]))

    for c in text_cols:
        q = ident(c)
        html, reply, moji, uniq, lines = con.execute(f"""
            SELECT count(*) FILTER (regexp_matches({q}, '(?i)<(html|body|div|table|br|p)[\\s>/]')),
                   count(*) FILTER (regexp_matches({q}, '(?im)^\\s*(from|fra|sent|sendt):\\s')
                                    OR regexp_matches({q}, '(?i)original message|opprinnelig melding')),
                   count(*) FILTER (contains({q}, chr(195)) OR contains({q}, chr(65533))),
                   count(DISTINCT hash(lower(regexp_replace(trim({q}), '\\s+', ' ', 'g')))),
                   quantile_disc(len(string_split({q}, chr(10))), [0.5, 0.95])
            FROM m WHERE {q} IS NOT NULL""").fetchone()
        filled = con.execute(f"SELECT count(*) FROM m WHERE {q} IS NOT NULL").fetchone()[0]
        print(f"\n== Text checks: {c}  ({filled:,} non-null)")
        print(f"  looks like HTML               {pct(html, filled)}")
        print(f"  quoted reply / forward header {pct(reply, filled)}")
        print(f"  broken encoding (mojibake)    {pct(moji, filled)}")
        print(f"  duplicates after normalising  {pct(filled - uniq, filled)}   (lowercase, whitespace)")
        print(f"  lines per message p50 / p95   {lines[0]} / {lines[1]}")

    for c in a.show_values:
        if c not in cols:
            print(f"\n!! no column {c!r}")
            continue
        print(f"\n== Most common values: {c}  (REAL VALUES - check before sharing)")
        for v, k in con.execute(f"SELECT {ident(c)}, count(*) k FROM m GROUP BY 1 "
                                f"ORDER BY k DESC LIMIT 30").fetchall():
            print(f"  {pct(k, n)}  {str(v)[:60]!r}")


if __name__ == "__main__":
    main()
