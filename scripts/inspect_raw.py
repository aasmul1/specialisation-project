#!/usr/bin/env python3
"""Second look at the real export: the questions profile_raw.py raised, answered with
counts only, so the output can be shared after you have read it.

    python scripts/inspect_raw.py

Covers placeholder strings ("None", "null"), id uniqueness, edited_id, error/retry,
the structure of parsed_result, text vs prompt_text, text length, duplicate groups
and senders. Two kinds of names are printed, marked [names]: the values of the
low-cardinality columns category / medium / department / retry, and JSON field names
seen in at least 0.1% of rows. Nothing else from the messages is printed.

Reads <data>/parquet from profile_raw.py. Run it in a CPU job like profile_raw.py.
"""
import argparse, pathlib

from profile_raw import DATA, connect, ident, lit, messages_view, pct

PLACEHOLDERS = ["", "None", "none", "null", "NULL", "nan", "NaN", "[]", "{}"]
BLANK = "('', 'None', 'none', 'null', 'NULL', 'nan', 'NaN')"
NAMED = ["category", "medium", "department", "retry"]     # few values, safe to name
KEY_MIN_SHARE = 0.001


def one(con, sql):
    return con.execute(sql).fetchone()


def section(title):
    print(f"\n== {title}")


def keys(con, title, sql_json, n_rows):
    """JSON field names (and one level of nesting) in at least KEY_MIN_SHARE of rows."""
    min_n = max(1, int(n_rows * KEY_MIN_SHARE))
    rows = con.execute(f"""
        WITH j AS ({sql_json}),
        kv AS (SELECT k, json_extract(j, k) AS v FROM (SELECT j, unnest(json_keys(j)) AS k
               FROM j WHERE json_type(j) = 'OBJECT')),
        flat AS (SELECT k AS name FROM kv
                 UNION ALL SELECT k || '.' || unnest(json_keys(v)) FROM kv WHERE json_type(v) = 'OBJECT')
        SELECT name, count(*) FROM flat GROUP BY 1 HAVING count(*) >= {min_n} ORDER BY 2 DESC LIMIT 60
    """).fetchall()
    print(f"  [names] {title}:")
    for name, k in rows:
        print(f"    {pct(k, n_rows)}  {name[:60]}")


def crosstab(con, row_col, col_col):
    """Row counts for every pair of values of two low-cardinality columns."""
    pairs = con.execute(f"SELECT {ident(row_col)}, {ident(col_col)}, count(*) FROM m "
                        f"GROUP BY ALL").fetchall()
    cols = sorted({c for _, c, _ in pairs}, key=str)
    rows = sorted({r for r, _, _ in pairs}, key=str)
    k = {(r, c): v for r, c, v in pairs}
    print(f"\n  [names] {row_col} x {col_col} (rows)")
    print(f"    {'':<14}" + "".join(f"{str(c)[:12]:>13}" for c in cols) + f"{'total':>13}")
    for r in rows:
        print(f"    {str(r)[:14]:<14}" + "".join(f"{k.get((r, c), 0):>13,}" for c in cols)
              + f"{sum(k.get((r, c), 0) for c in cols):>13,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    a = ap.parse_args()
    con = connect(a.data / "parquet" / ".tmp")
    messages_view(con, a.data / "parquet")
    con.execute(f"CREATE MACRO blank(x) AS x IS NULL OR trim(x) IN {BLANK}")
    n = one(con, "SELECT count(*) FROM m")[0]
    cols = [r[0] for r in con.execute("DESCRIBE m").fetchall() if r[0] != "__file"]

    section("Placeholder strings per column (exact, after trim)")
    for c in cols:
        q = ident(c)
        counts = one(con, "SELECT " + ", ".join(
            f"count(*) FILTER (trim({q}) = {lit(p)})" for p in PLACEHOLDERS) + " FROM m")
        found = [f"{p or 'empty'!r}: {k:,}" for p, k in zip(PLACEHOLDERS, counts) if k]
        if found:
            print(f"  {c:<20} {', '.join(found)}")

    section("[names] Low-cardinality columns")
    for c in NAMED:
        vals = con.execute(f"SELECT {ident(c)}, count(*) k FROM m GROUP BY 1 ORDER BY k DESC").fetchall()
        print(f"  {c}: " + ", ".join(f"{str(v)[:30]!r} {100 * k / n:.1f}%" for v, k in vals))
    for row_col, col_col in (("department", "medium"), ("department", "category"), ("medium", "category")):
        crosstab(con, row_col, col_col)

    section("id")
    ids, dup_groups, dup_rows, same_text = one(con, """
        WITH g AS (SELECT id, count(*) k, count(DISTINCT text) t FROM m GROUP BY id)
        SELECT count(*), count(*) FILTER (k > 1), sum(k) FILTER (k > 1), count(*) FILTER (k > 1 AND t = 1) FROM g""")
    print(f"  {n:,} rows, {ids:,} distinct ids; {dup_groups:,} ids occur more than once "
          f"({dup_rows or 0:,} rows), {same_text:,} of those with the same text every time")

    section("edited_id")
    edited, distinct_e, self_ref, hit = one(con, """
        SELECT count(*), count(DISTINCT edited_id), count(*) FILTER (edited_id = id),
               count(*) FILTER (edited_id IN (SELECT id FROM m))
        FROM m WHERE NOT blank(edited_id)""")
    print(f"  rows with edited_id: {pct(edited, n)}, {distinct_e:,} distinct; points at itself: {self_ref:,}; "
          f"points at a row in the export: {hit:,}")
    if hit:
        same_text, same_cat, same_parsed, later = one(con, """
            SELECT count(*) FILTER (e.text = o.text), count(*) FILTER (e.category = o.category),
                   count(*) FILTER (e.parsed_result = o.parsed_result),
                   count(*) FILTER (try_cast(e.created_at AS TIMESTAMP) > try_cast(o.created_at AS TIMESTAMP))
            FROM m e JOIN m o ON e.edited_id = o.id WHERE NOT blank(e.edited_id) AND e.id <> o.id""")
        print(f"  compared with the row it points at: same text {same_text:,}, same category {same_cat:,}, "
              f"same parsed_result {same_parsed:,}, created later {later:,}")
    by_user = one(con, "SELECT count(*) FILTER (NOT blank(user_id)), "
                       "count(*) FILTER (NOT blank(user_id) AND NOT blank(edited_id)) FROM m")
    print(f"  rows with user_id: {pct(by_user[0], n)}; with both user_id and edited_id: {by_user[1]:,}")

    section("error and retry")
    err, err_empty = one(con, """SELECT count(*), count(*) FILTER (trim(parsed_result) IN ('[]', '{}'))
                                 FROM m WHERE NOT blank(error)""")
    print(f"  rows with an error: {pct(err, n)}; of those with empty parsed_result: {err_empty:,}")
    for r, k, e in con.execute("""SELECT retry, count(*), count(*) FILTER (NOT blank(error))
                                  FROM m GROUP BY 1 ORDER BY 1""").fetchall():
        print(f"  retry {r}: {pct(k, n)}   with error {e:,}")

    section("parsed_result")
    valid, arr, obj, empty = one(con, """
        SELECT count(*) FILTER (json_valid(parsed_result)),
               count(*) FILTER (json_valid(parsed_result) AND json_type(parsed_result) = 'ARRAY'),
               count(*) FILTER (json_valid(parsed_result) AND json_type(parsed_result) = 'OBJECT'),
               count(*) FILTER (trim(parsed_result) IN ('[]', '{}'))
        FROM m""")
    print(f"  valid JSON {pct(valid, n)}; list {pct(arr, n)}; single object {pct(obj, n)}; empty {pct(empty, n)}")
    con.execute("""
        CREATE TEMP TABLE items AS
        SELECT id, category, unnest(CASE WHEN json_type(parsed_result) = 'OBJECT' THEN [parsed_result::JSON]
                                         ELSE from_json(parsed_result, '["JSON"]') END) AS item
        FROM m WHERE json_valid(parsed_result) AND json_type(parsed_result) IN ('ARRAY', 'OBJECT')""")
    n_items, cargo = one(con, """SELECT count(*), count(*) FILTER (json_type(item) = 'OBJECT'
                                 AND list_contains(json_keys(item), 'Size')) FROM items""")
    print(f"  {n_items:,} items: cargo (has Size) {pct(cargo, n_items)}, other (tonnage) {pct(n_items - cargo, n_items)}")
    buckets = con.execute("""
        WITH c AS (SELECT CASE WHEN NOT json_valid(parsed_result) THEN NULL
                               WHEN json_type(parsed_result) = 'ARRAY' THEN json_array_length(parsed_result)
                               WHEN json_type(parsed_result) = 'OBJECT' THEN 1 ELSE 0 END AS k FROM m)
        SELECT CASE WHEN k IS NULL THEN 'invalid' WHEN k <= 2 THEN k::VARCHAR WHEN k <= 5 THEN '3-5'
                    WHEN k <= 10 THEN '6-10' WHEN k <= 50 THEN '11-50' ELSE '>50' END b, count(*), min(k)
        FROM c GROUP BY 1 ORDER BY 3 NULLS LAST""").fetchall()
    print("  items per message: " + ", ".join(f"{b}: {100 * k / n:.1f}%" for b, k, _ in buckets))
    print("  [names] by category: share with at least one item, mean items")
    for c, k, with_items, mean in con.execute("""
            WITH c AS (SELECT category, CASE WHEN json_valid(parsed_result) AND json_type(parsed_result) = 'ARRAY'
                                             THEN json_array_length(parsed_result)
                                             WHEN json_valid(parsed_result) AND json_type(parsed_result) = 'OBJECT'
                                             THEN 1 ELSE 0 END AS k FROM m)
            SELECT category, count(*), count(*) FILTER (k > 0), avg(k) FROM c GROUP BY 1 ORDER BY 2 DESC""").fetchall():
        print(f"    {str(c)[:30]!r:<32} {k:>9,} rows  {100 * with_items / k:5.1f}% with items  mean {mean:.2f}")
    keys(con, "item fields", "SELECT item AS j FROM items", n_items)

    section("text vs prompt_text")
    for med, k, same, longer in con.execute("""
            SELECT medium, count(*), count(*) FILTER (text = prompt_text),
                   count(*) FILTER (length(prompt_text) > length(text)) FROM m GROUP BY 1 ORDER BY 2 DESC""").fetchall():
        print(f"  [names] medium {str(med)[:20]!r}: identical {pct(same, k)}, prompt_text longer {pct(longer, k)}")

    section("text length (characters; roughly 4 characters per token)")
    for b, k in con.execute("""
            WITH c AS (SELECT length(text) l FROM m WHERE text IS NOT NULL)
            SELECT CASE WHEN l <= 1000 THEN '<=1k' WHEN l <= 2000 THEN '1-2k' WHEN l <= 4000 THEN '2-4k'
                        WHEN l <= 8000 THEN '4-8k' WHEN l <= 16000 THEN '8-16k' WHEN l <= 32000 THEN '16-32k'
                        WHEN l <= 100000 THEN '32-100k' ELSE '>100k' END, count(*)
            FROM c GROUP BY 1 ORDER BY min(l)""").fetchall():
        print(f"  {b:<8} {pct(k, n)}")

    section("Duplicate groups (same text after lowercase + whitespace)")
    con.execute("""
        CREATE TEMP TABLE d AS
        SELECT hash(lower(regexp_replace(trim(text), '\\s+', ' ', 'g'))) h, lower(trim(created_by)) s,
               category, hash(parsed_result) p FROM m WHERE text IS NOT NULL""")
    for b, groups, rows in con.execute("""
            WITH g AS (SELECT h, count(*) k FROM d GROUP BY h)
            SELECT CASE WHEN k = 1 THEN '1' WHEN k = 2 THEN '2' WHEN k <= 5 THEN '3-5' WHEN k <= 20 THEN '6-20'
                        WHEN k <= 100 THEN '21-100' ELSE '>100' END, count(*), sum(k)
            FROM g GROUP BY 1 ORDER BY min(k)""").fetchall():
        print(f"  group size {b:<7} {groups:>10,} groups  {pct(rows, n)} of rows")
    multi, senders, cats, parsed = one(con, """
        WITH g AS (SELECT h, count(*) k, count(DISTINCT s) s, count(DISTINCT category) c, count(DISTINCT p) p
                   FROM d GROUP BY h HAVING count(*) > 1)
        SELECT count(*), count(*) FILTER (s > 1), count(*) FILTER (c > 1), count(*) FILTER (p > 1) FROM g""")
    print(f"  of {multi:,} groups with 2+ copies: several senders {pct(senders, multi)}, "
          f"different category {pct(cats, multi)}, different parsed_result {pct(parsed, multi)}")

    section("Senders (created_by, lowercased)")
    s_n, s_multi, domains = one(con, """
        SELECT count(DISTINCT lower(trim(created_by))), count(*) FILTER (regexp_matches(created_by, '[,;]')),
               count(DISTINCT split_part(lower(trim(created_by)), '@', 2))
        FROM m WHERE NOT blank(created_by)""")
    print(f"  {s_n:,} senders, {domains:,} domains; rows whose created_by holds , or ;: {s_multi:,}")
    q50, q90, q99, qmax, ge10, ge100, ge1000 = one(con, """
        WITH g AS (SELECT count(*) k FROM m WHERE NOT blank(created_by) GROUP BY lower(trim(created_by)))
        SELECT quantile_disc(k, 0.5), quantile_disc(k, 0.9), quantile_disc(k, 0.99), max(k),
               count(*) FILTER (k >= 10), count(*) FILTER (k >= 100), count(*) FILTER (k >= 1000) FROM g""")
    print(f"  messages per sender p50 {q50} / p90 {q90} / p99 {q99} / max {qmax:,}; "
          f"senders with 10+ {ge10:,}, 100+ {ge100:,}, 1000+ {ge1000:,}")
    for top in (1, 10, 100):
        k = one(con, f"""SELECT sum(k) FROM (SELECT count(*) k FROM m WHERE NOT blank(created_by)
                         GROUP BY lower(trim(created_by)) ORDER BY k DESC LIMIT {top})""")[0]
        print(f"  top {top:>3} senders: {pct(k, n)} of rows")
    same_by, same_at = one(con, "SELECT count(*) FILTER (created_by = updated_by), "
                                "count(*) FILTER (created_at = updated_at) FROM m")
    print(f"  created_by = updated_by {pct(same_by, n)}; created_at = updated_at {pct(same_at, n)}")
    print(f"  distinct user_id (not blank): {one(con, 'SELECT count(DISTINCT user_id) FROM m WHERE NOT blank(user_id)')[0]:,}")

    section("raw_input and processing_events")
    for c in ("raw_input", "processing_events"):
        q = ident(c)
        valid, arr, obj = one(con, f"""SELECT count(*) FILTER (json_valid({q})),
            count(*) FILTER (json_valid({q}) AND json_type({q}) = 'ARRAY'),
            count(*) FILTER (json_valid({q}) AND json_type({q}) = 'OBJECT') FROM m""")
        print(f"  {c}: valid JSON {pct(valid, n)}; list {pct(arr, n)}; object {pct(obj, n)}")
        if obj:
            keys(con, f"{c} fields", f"SELECT {q}::JSON AS j FROM m WHERE json_valid({q}) "
                                    f"AND json_type({q}) = 'OBJECT'", obj)
        if arr:
            keys(con, f"{c} list element fields", f"""SELECT unnest(from_json({q}, '["JSON"]')) AS j
                 FROM m WHERE json_valid({q}) AND json_type({q}) = 'ARRAY'""", arr)


if __name__ == "__main__":
    main()
