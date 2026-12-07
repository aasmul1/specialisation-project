#!/usr/bin/env python3
"""Split example_data_llm.tsv into flat, semicolon-separated CSVs.

Writes three files to output/, all one-record-per-line (no embedded
newlines) and Excel-friendly (UTF-8 BOM, ';' delimiter):

  *_messages.csv  one row per message      (1000 rows), incl. the "glossary"
                  column when the input has been through annotate.py
  *_cargoes.csv   one row per parsed cargo (joined on message_id)
  *_vessels.csv   one row per parsed vessel/position

Newlines inside message bodies are escaped as literal \\n so every record
stays on a single line.

Usage:  python tsv_to_csv.py [input.tsv] [--decimal-comma]
"""
import csv, json, sys, pathlib

args = [a for a in sys.argv[1:] if not a.startswith("--")]
# Norwegian/European Excel reads "1.25" as text; --decimal-comma writes "1,25"
DECIMAL_COMMA = "--decimal-comma" in sys.argv

ROOT = pathlib.Path(__file__).resolve().parent.parent
src = pathlib.Path(args[0]) if args else ROOT / "data" / "example_data_llm.tsv"
stem = ROOT / "output" / src.stem

csv.field_size_limit(10**9)

DELIM = ";"


def flat(value):
    """Scalar -> string; list/dict -> compact JSON so it still fits one cell."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if DECIMAL_COMMA and isinstance(value, float):
        return repr(value).replace(".", ",")
    return one_line(str(value))


def one_line(s):
    return s.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n").strip()


def expand(item):
    """Flatten one parsed item; nested dicts become dotted columns."""
    out = {}
    for k, v in item.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                out[f"{k}.{k2}"] = flat(v2)
        else:
            out[k] = flat(v)
    return out


messages, cargoes, vessels = [], [], []

with src.open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        mid = row["id"].strip('"')
        messages.append({
            "message_id": mid,
            "created_at": row["created_at"],
            "medium": row["medium"],
            "category": row["category"],
            "from": row["created_by"],
            "to": row["source"],
            "text": one_line(row["text"]),
            "prompt_differs": "TRUE" if row["prompt_text"] != row["text"] else "FALSE",
            # present when the input came from annotate.py's glossary layer
            "glossary": one_line(row.get("glossary", "")),
        })
        try:
            parsed = json.loads(row["parsed_result"]) if row["parsed_result"] else []
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            parsed = [parsed]
        for i, item in enumerate(parsed, 1):
            rec = {"message_id": mid, "item_no": i,
                   "created_at": row["created_at"], "from": row["created_by"]}
            rec.update(expand(item))
            # cargo items carry Size/Laycan; vessel positions carry VesselName/OpenPort
            (cargoes if "Size" in item else vessels).append(rec)


def write(rows, path):
    if not rows:
        return
    cols, seen = [], set()
    for r in rows:                       # union of keys, first-seen order
        for k in r:
            if k not in seen:
                seen.add(k)
                cols.append(k)
    # SizeClean/Rate are objects in most rows and null in the rest; keep only
    # the flattened "SizeClean.Amount" style columns, drop the bare fallback.
    nested = {k.split(".", 1)[0] for k in cols if "." in k}
    cols = [k for k in cols if k not in nested]
    rows = [{k: v for k, v in r.items() if k not in nested} for r in rows]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter=DELIM,
                           quoting=csv.QUOTE_MINIMAL, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows):5d} rows x {len(cols):2d} cols -> {path.name}")


write(messages, pathlib.Path(f"{stem}_messages.csv"))
write(cargoes, pathlib.Path(f"{stem}_cargoes.csv"))
write(vessels, pathlib.Path(f"{stem}_vessels.csv"))
