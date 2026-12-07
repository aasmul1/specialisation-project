#!/usr/bin/env python3
"""Turn the dataset into SFT examples: message text in, {"category", "items"} JSON out.

    python scripts/llm/build_sft_data.py [--config configs/local.yaml]

Writes
  data/splits.csv            message_id;split - shared by every experiment
  data/sft/train|val|test.jsonl
  data/sft/schema.json       cargo / tonnage field names, used in the prompt

The split is ~80/10/10 and grouped by sender: nobody's messages are in two
splits, so test scores are for senders the model has never seen. Duplicates are
dropped first (dataset.load). An existing data/splits.csv is reused, so every
machine trains and tests on the same messages (the search below depends on the
scikit-learn version); --resplit computes a new one. The input is prompt_text - what the labelling LLM
saw (text plus a "Conversation in ... group" prefix for Teams messages) - with
URLs and blank-line runs shrunk by common.clean_text.
"""
import argparse, csv, json
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from common import (ROOT, SFT_DIR, chat, clean_text, load_config, strip_nulls,
                    system_prompt, write_jsonl)
from dataset import SPLITS, load, load_split, sender


def items_of(row):
    parsed = json.loads(row["parsed_result"]) if row["parsed_result"] else []
    return [parsed] if isinstance(parsed, dict) else parsed


def schema(rows):
    """Field names in first-seen order; nested objects shown as Name{a, b}."""
    fields = {"cargo": {}, "tonnage": {}}
    for row in rows:
        for item in items_of(row):
            kind = "cargo" if "Size" in item else "tonnage"   # same rule as tsv_to_csv.py
            for k, v in item.items():
                sub = fields[kind].setdefault(k, {})
                if isinstance(v, dict):
                    sub.update(dict.fromkeys(v))
    return {kind: [f"{k}{{{', '.join(sub)}}}" if sub else k for k, sub in f.items()]
            for kind, f in fields.items()}


def assign_splits(rows, seeds=500):
    """Fold 0 of a 10-fold sender-grouped split is test, fold 1 is val.

    A few senders have 30-60 messages, so a fold can come out at half the
    intended size or with one category piled up in it. Of the first `seeds`
    shuffles, keep the one whose test and val sets are closest to 10% of the
    rows each, with the categories in the same proportions as the whole set.
    """
    y = [r["category"] for r in rows]
    groups = [sender(r) for r in rows]
    target = len(rows) / 10
    share = {c: n / len(y) for c, n in Counter(y).items()}
    best = None
    for seed in range(seeds):
        folds = list(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
                     .split(np.zeros(len(rows)), y, groups=groups))
        test, val = folds[0][1], folds[1][1]
        if any(len({y[i] for i in part}) < 3 for part in (test, val)):
            continue
        cost = 0
        for part in (test, val):
            counts = Counter(y[i] for i in part)
            cost += abs(len(part) - target) + sum(abs(counts[c] - s * target) for c, s in share.items())
        if best is None or cost < best[0]:
            best = (cost, seed, test, val)
    _, seed, test, val = best
    split = ["train"] * len(rows)
    for i in test:
        split[i] = "test"
    for i in val:
        split[i] = "val"
    print(f"split seed {seed}")
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "local.yaml"),
                    help="only used to report token lengths with that model's tokenizer")
    ap.add_argument("--resplit", action="store_true",
                    help="compute a new split even if data/splits.csv exists (changes every test score)")
    a = ap.parse_args()

    rows = load()
    SFT_DIR.mkdir(parents=True, exist_ok=True)
    (SFT_DIR / "schema.json").write_text(json.dumps(schema(rows), indent=1), encoding="utf-8")

    if SPLITS.exists() and not a.resplit:
        known = load_split()
        missing = [r["id"] for r in rows if r["id"] not in known]
        if missing:
            raise SystemExit(f"{len(missing)} messages are not in {SPLITS}; use --resplit for a new split")
        split = [known[r["id"]] for r in rows]
        print(f"using the existing split in {SPLITS.name}")
    else:
        split = assign_splits(rows)
        with open(SPLITS, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["message_id", "split"])
            w.writerows((r["id"], s) for r, s in zip(rows, split))

    examples = {"train": [], "val": [], "test": []}
    for r, s in zip(rows, split):
        target = {"category": r["category"], "items": strip_nulls(items_of(r))}
        examples[s].append({
            "id": r["id"], "sender": sender(r), "medium": r["medium"],
            "category": r["category"], "input": clean_text(r["prompt_text"]),
            "target": json.dumps(target, ensure_ascii=False, separators=(",", ":")),
        })
    for s, ex in examples.items():
        write_jsonl(SFT_DIR / f"{s}.jsonl", ex)
        cats = Counter(e["category"] for e in ex)
        print(f"{s:5s} {len(ex):4d} rows  {len({e['sender'] for e in ex}):3d} senders  "
              + "  ".join(f"{c} {n}" for c, n in sorted(cats.items())))

    # no sender may appear in two splits - that is the whole point of the split
    owners = {}
    for s, ex in examples.items():
        for e in ex:
            owners.setdefault(e["sender"], set()).add(s)
    assert all(len(v) == 1 for v in owners.values()), "a sender is in more than one split"

    try:
        from transformers import AutoTokenizer
        cfg = load_config(a.config)
        tok = AutoTokenizer.from_pretrained(cfg["model"])
    except Exception as e:                      # token stats are a nice-to-have
        print(f"\n(token lengths skipped: {e})")
        return
    system = system_prompt(cfg.get("prompt", "full"))
    lens = np.array([len(tok.apply_chat_template(chat(system, e["input"], e["target"]), tokenize=True))
                     for ex in examples.values() for e in ex])
    limit = cfg["max_seq_len"]
    print(f"\ntokens per example ({cfg['model']}): median {int(np.median(lens))}, "
          f"p90 {int(np.percentile(lens, 90))}, max {lens.max()}; "
          f"{int((lens > limit).sum())} over max_seq_len {limit} (skipped in training)")


if __name__ == "__main__":
    main()
