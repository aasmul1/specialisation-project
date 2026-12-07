"""Shared loading of the message dataset, so every experiment sees the same rows
and the same train/val/test split.

    from dataset import load, load_split
"""
import csv, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "example_data_llm.tsv"
SPLITS = ROOT / "data" / "splits.csv"
csv.field_size_limit(10**9)


def load(path=DATA, quiet=False):
    """Messages with exact duplicates (same text after whitespace) dropped."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    seen, out = set(), []
    for r in rows:
        r["id"] = r["id"].strip('"')
        key = re.sub(r"\s+", " ", r["text"]).strip().lower()
        if key not in seen:
            seen.add(key)
            out.append(r)
    if not quiet:
        print(f"{len(rows)} messages, {len(rows) - len(out)} duplicates dropped -> {len(out)}")
    return out


def sender(row):
    return row["created_by"].strip().lower()


def load_split(path=SPLITS):
    """{message_id: "train" | "val" | "test"} as written by llm/build_sft_data.py."""
    if not pathlib.Path(path).exists():
        raise SystemExit(f"{path} not found - run scripts/llm/build_sft_data.py first")
    with open(path, encoding="utf-8", newline="") as f:
        return {r["message_id"]: r["split"] for r in csv.DictReader(f, delimiter=";")}
