#!/usr/bin/env python3
"""Build the cleaned CARGO / TONNAGE dataset from the Parquet files of profile_raw.py.

    python scripts/clean_raw.py
    python scripts/clean_raw.py --all     # every category, no deduplication -> messages_all.parquet

Keeps rows labelled CARGO or TONNAGE without a processing error, drops versions that a
later edit replaced and repeated ids, cleans the text with email_clean.clean (HTML,
quoted replies, signatures, disclaimers out; addresses, URLs, phones masked), then
drops near-empty texts and duplicates: of a group with the same cleaned text the
earliest row is kept, and groups whose copies carry different labels are dropped.

Writes <data>/clean/messages.parquet with
  id, created_at, category, department, medium, sender, domain (md5 prefixes, for
  grouped splits), text (cleaned), n_chars, n_copies, actions, parsed_result
and clean_stats.json next to it. Prints counts only.

--all is the input of the duplicate noise meter (near_dups.py, noise_meter.py): the same
filters except the category (rows without one are dropped), the same cleaning, but no
deduplication, written to <data>/clean/messages_all.parquet with in_final (row is in
messages.parquet), raw_h / prompt_h (hashes of the raw text and of the prompt the
labelling LLM saw) and model (the LLM(s) named in processing_events). messages.parquet,
clean_stats.json and the splits are left alone.
"""
import argparse, json, multiprocessing as mp, os, pathlib, time
from collections import Counter

from email_clean import VERSION, clean
from profile_raw import DATA, connect, lit, messages_view, pct

LABELS = ("CARGO", "TONNAGE")
MIN_CHARS = 20                  # shorter cleaned texts carry no signal
BLANK = "('', 'None', 'none', 'null', 'NULL', 'nan', 'NaN')"


def clean_batch(rows):
    out = []
    for mid, text in rows:
        cleaned, did = clean(text)
        out.append((mid, cleaned, ",".join(sorted(did))))
    return out


def batches(cur, size=2000):
    while rows := cur.fetchmany(size):
        yield rows


def write_all(con, out_dir, tmp):
    """--all: every cleaned row, duplicates included, for the noise meter."""
    final = out_dir / "messages.parquet"
    in_final = (f"c.id IN (SELECT id FROM read_parquet({lit(final)}))" if final.exists() else "NULL::BOOLEAN")
    out = out_dir / "messages_all.parquet"
    con.execute(f"""
        COPY (SELECT c.* EXCLUDE (raw_chars), {in_final} AS in_final, b.raw_h, b.prompt_h, b.model
              FROM c JOIN (SELECT * FROM base WHERE dropped IS NULL) b USING (id)   -- not the repeated-id rows
              ORDER BY c.created_at)
        TO {lit(out)} (FORMAT parquet, COMPRESSION zstd)""")
    tmp.unlink()
    print("\n== [names] messages_all by category")
    for cat, k, models in con.execute(f"""SELECT category, count(*), count(DISTINCT model)
                                         FROM read_parquet({lit(out)}) GROUP BY 1 ORDER BY 2 DESC""").fetchall():
        print(f"  {str(cat)[:30]:<30} {k:>9,} rows   {models} distinct model strings")
    print(f"\nwrote {out} ({out.stat().st_size / 1e9:.2f} GB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--all", action="store_true", help="every category, no deduplication -> messages_all.parquet")
    a = ap.parse_args()
    os.umask(0o007)                                  # new files: project group only
    out_dir = a.data / "clean"
    out_dir.mkdir(exist_ok=True)
    con = connect(a.data / "parquet" / ".tmp")
    messages_view(con, a.data / "parquet")
    con.execute(f"CREATE MACRO blank(x) AS x IS NULL OR trim(x) IN {BLANK}")
    n = con.execute("SELECT count(*) FROM m").fetchone()[0]

    labels = ", ".join(lit(c) for c in LABELS)
    wrong_category = "blank(category)" if a.all else f"category NOT IN ({labels})"
    con.execute(f"""
        CREATE TABLE base AS          -- not TEMP: the cursor below must see it
        SELECT id, created_at, category, department, medium, created_by, text, parsed_result,
               hash(text) AS raw_h, CASE WHEN blank(prompt_text) THEN NULL ELSE hash(prompt_text) END AS prompt_h,
               CASE WHEN json_valid(processing_events) THEN nullif(array_to_string(list_sort(list_distinct(  -- drops NULLs too
                   json_extract_string(processing_events, '$[*].data.model'))), '|'), '') END AS model,
               CASE WHEN {wrong_category} THEN 'other category'
                    WHEN NOT blank(error) THEN 'processing error'
                    WHEN blank(text) THEN 'no text'
                    WHEN id IN (SELECT edited_id FROM m WHERE NOT blank(edited_id)) THEN 'replaced by an edit'
                    WHEN row_number() OVER (PARTITION BY id ORDER BY created_at) > 1 THEN 'repeated id'
               END AS dropped
        FROM m""")
    print("== Rows dropped before cleaning")
    for reason, k in con.execute("SELECT dropped, count(*) FROM base WHERE dropped IS NOT NULL "
                                 "GROUP BY 1 ORDER BY 2 DESC").fetchall():
        print(f"  {reason:<22} {pct(k, n)}")
    kept = con.execute("SELECT count(*) FROM base WHERE dropped IS NULL").fetchone()[0]
    print(f"  {'left':<22} {pct(kept, n)}")

    t = time.time()
    tmp = out_dir / "cleaned.jsonl.part"
    actions = Counter()
    cur = con.cursor()
    cur.execute("SELECT id, text FROM base WHERE dropped IS NULL")
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    # spawn, not fork: forking a process that runs DuckDB's threads can deadlock the children
    with mp.get_context("spawn").Pool(cpus) as pool, tmp.open("w", encoding="utf-8") as f:
        n_done = 0
        for done in pool.imap(clean_batch, batches(cur), chunksize=1):
            for mid, text, did in done:
                f.write(json.dumps({"id": mid, "text": text, "actions": did}, ensure_ascii=False) + "\n")
                actions.update(did.split(",") if did else ["nothing"])
            n_done += len(done)
            if n_done % 50_000 < len(done):
                print(f"  cleaned {n_done:,} of {kept:,} ({(time.time() - t) / 60:.1f} min)", flush=True)
    print(f"\n== Cleaning ({time.time() - t:.0f} s, {cpus} processes; share of the {kept:,} rows)")
    for act, k in actions.most_common():
        print(f"  {act:<18} {pct(k, kept)}")

    con.execute(f"""
        CREATE TEMP TABLE c AS
        SELECT b.id, b.created_at, b.category, b.department, b.medium,
               CASE WHEN blank(b.created_by) THEN NULL ELSE md5(lower(trim(b.created_by)))[:16] END AS sender,
               CASE WHEN blank(b.created_by) THEN NULL
                    ELSE md5(split_part(lower(trim(b.created_by)), '@', 2))[:16] END AS domain,
               j.text, length(j.text) AS n_chars, j.actions, b.parsed_result, length(b.text) AS raw_chars,
               hash(lower(regexp_replace(j.text, '\\s+', ' ', 'g'))) AS h
        FROM base b JOIN read_json({lit(tmp)}, format = 'newline_delimited',
                                   columns = {{'id': 'VARCHAR', 'text': 'VARCHAR', 'actions': 'VARCHAR'}}) j USING (id)
        WHERE b.dropped IS NULL""")
    if a.all:
        return write_all(con, out_dir, tmp)
    short = con.execute(f"SELECT count(*) FROM c WHERE n_chars < {MIN_CHARS}").fetchone()[0]
    con.execute(f"""
        CREATE TEMP TABLE g AS
        SELECT h, count(*) AS n_copies, count(DISTINCT category) AS n_labels FROM c
        WHERE n_chars >= {MIN_CHARS} GROUP BY h""")
    conflict_groups, conflict_rows = con.execute(
        "SELECT count(*), sum(n_copies) FROM g WHERE n_labels > 1").fetchone()
    con.execute(f"""
        CREATE TEMP TABLE final AS
        SELECT c.* EXCLUDE (h), g.n_copies FROM c JOIN g USING (h)
        WHERE c.n_chars >= {MIN_CHARS} AND g.n_labels = 1
        QUALIFY row_number() OVER (PARTITION BY c.h ORDER BY c.created_at, c.id) = 1""")
    final = con.execute("SELECT count(*) FROM final").fetchone()[0]
    dups = kept - short - (conflict_rows or 0) - final
    print("\n== Rows dropped after cleaning")
    print(f"  {'under ' + str(MIN_CHARS) + ' characters':<28} {pct(short, n)}")
    print(f"  {'conflicting labels':<28} {pct(conflict_rows or 0, n)}   ({conflict_groups:,} texts seen as both)")
    print(f"  {'duplicate text':<28} {pct(dups, n)}")
    print(f"  {'final':<28} {pct(final, n)}")

    lq = lambda col: con.execute(f"SELECT quantile_disc({col}, [0.5, 0.9, 0.99]) FROM final").fetchone()[0]
    print(f"\n== Length (characters) p50 / p90 / p99: before {lq('raw_chars')}  after {lq('n_chars')}")
    print("\n== [names] Final rows by category x department x medium")
    for row in con.execute("SELECT category, department, medium, count(*) FROM final "
                           "GROUP BY ALL ORDER BY 4 DESC").fetchall():
        print(f"  {row[0]:<10} {str(row[1]):<10} {str(row[2]):<8} {row[3]:>9,}")
    senders, domains = con.execute("SELECT count(DISTINCT sender), count(DISTINCT domain) FROM final").fetchone()
    print(f"  {senders:,} senders, {domains:,} domains")

    out = out_dir / "messages.parquet"
    con.execute(f"COPY (SELECT * EXCLUDE (raw_chars) FROM final ORDER BY created_at) TO {lit(out)} "
                f"(FORMAT parquet, COMPRESSION zstd)")
    tmp.unlink()
    (out_dir / "clean_stats.json").write_text(json.dumps({
        "email_clean_version": VERSION, "rows_in": n, "rows_out": final,
        "actions": dict(actions), "created": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    print(f"\nwrote {out} ({out.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
