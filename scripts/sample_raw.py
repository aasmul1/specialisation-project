#!/usr/bin/env python3
"""Write a random sample of the real messages to a self-contained HTML page for reading.

    python scripts/sample_raw.py                                  # 50 random messages
    python scripts/sample_raw.py --n 200 --seed 1
    python scripts/sample_raw.py --where "length(body) < 2000"    # any DuckDB SQL condition
    python scripts/sample_raw.py --clean --where "actions LIKE '%reply cut%'"   # cleaned texts

Reads the Parquet files written by profile_raw.py and writes
<data>/samples/sample_s<seed>_n<n>[_<tag>].html  (default <data>: /cluster/projects/ShipBrokerLLM/data)

The page holds real e-mails: open it on IDUN (Jupyter in Open OnDemand) and keep it under
/cluster/projects - not on the laptop, not in git. Nothing from the messages goes to the terminal.
The same --seed always gives the same messages.
"""
import argparse, html, os, pathlib
import duckdb

from profile_raw import DATA, messages_view

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
  :root{--bg:#fbfbfa;--panel:#fff;--line:#e3e2df;--ink:#22201d;--muted:#78736c}
  @media (prefers-color-scheme:dark){:root{--bg:#16151a;--panel:#1e1d23;--line:#33323a;--ink:#e8e6e3;--muted:#9b968f}}
  body{margin:0;padding:16px;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif}
  h1{font-size:15px;margin:0 0 4px} .meta{color:var(--muted);font-size:12px;margin-bottom:16px}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin-bottom:14px;max-width:1100px}
  .n{color:var(--muted);font-size:12px} dl{margin:6px 0 0;display:grid;grid-template-columns:max-content 1fr;gap:4px 14px}
  dt{color:var(--muted);font-size:12px;padding-top:2px} dd{margin:0;min-width:0}
  pre{margin:0;white-space:pre-wrap;word-break:break-word;font:12.5px/1.45 ui-monospace,Consolas,monospace}
  .null{color:var(--muted);font-style:italic}
</style></head><body>
<h1>__TITLE__</h1><div class="meta">__META__</div>
__CARDS__
</body></html>
"""


def cell(v):
    if v is None:
        return '<span class="null">null</span>'
    s = html.escape(str(v))
    return f"<pre>{s}</pre>" if "\n" in s or len(s) > 120 else s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--where", default="true", help="SQL condition on the columns, e.g. \"medium = 'email'\"")
    ap.add_argument("--tag", default="", help="added to the file name, e.g. short or html")
    ap.add_argument("--clean", action="store_true",
                    help="sample the cleaned CARGO/TONNAGE set (clean_raw.py) instead of the raw export")
    a = ap.parse_args()
    os.umask(0o007)                                  # new files: project group only

    con = duckdb.connect()
    messages_view(con, a.data / ("clean" if a.clean else "parquet"))
    cols = [r[0] for r in con.execute("DESCRIBE m").fetchall()]
    total = con.execute(f"SELECT count(*) FROM m WHERE {a.where}").fetchone()[0]
    # ordering by a seeded hash of the whole row: repeatable, and parallel unlike reservoir sampling
    order = "hash(" + ", ".join('"' + c.replace('"', '""') + '"' for c in cols) + f", {a.seed})"
    rows = con.execute(f"SELECT * FROM m WHERE {a.where} ORDER BY {order} LIMIT {a.n}").fetchall()

    cards = []
    for i, r in enumerate(rows, 1):
        fields = "".join(f"<dt>{html.escape(c)}</dt><dd>{cell(v)}</dd>" for c, v in zip(cols, r))
        cards.append(f'<div class="card"><div class="n">#{i}</div><dl>{fields}</dl></div>')
    title = f"Sample of {len(rows)} messages (seed {a.seed})"
    meta = html.escape(f"{len(rows)} of {total:,} rows matching: {a.where}")
    out_dir = a.data / "samples"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"sample{'_clean' if a.clean else ''}_s{a.seed}_n{a.n}{'_' + a.tag if a.tag else ''}.html"
    out.write_text(PAGE.replace("__TITLE__", title).replace("__META__", meta)
                   .replace("__CARDS__", "\n".join(cards)), encoding="utf-8")
    print(f"{len(rows)} of {total:,} matching rows -> {out}")


if __name__ == "__main__":
    main()
