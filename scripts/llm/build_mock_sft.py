#!/usr/bin/env python3
"""Turn the mock emails into SFT examples, in the same format as build_sft_data.py.

    python generate_mock_broker_emails.py              # once: data/mock/*.jsonl
    python scripts/llm/build_mock_sft.py [--config configs/local.yaml]

Writes
  data/sft_mock/train|val|test|test_iid.jsonl   {"id", "sender", "medium", "category", "input", "target"}
  data/sft_mock/schema.json                     copy of data/sft/schema.json, so the full
                                                instruction is the same for both datasets

The splits come from the generator: val/test use senders, broker houses,
charterers and vessel names that never appear in train; test_iid uses the train
names. The input is the email with URLs and blank-line runs shrunk by
common.clean_text, exactly as for the real data.
"""
import argparse, json, pathlib
from collections import Counter

import numpy as np

from common import (DATASETS, ROOT, chat, clean_text, load_config, read_jsonl, strip_nulls,
                    system_prompt, write_jsonl)

SRC = ROOT / "data" / "mock"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC), help="output folder of generate_mock_broker_emails.py")
    ap.add_argument("--config", default=str(ROOT / "configs" / "local.yaml"),
                    help="only used to report token lengths with that model's tokenizer")
    a = ap.parse_args()

    out = DATASETS["mock"]
    out.mkdir(parents=True, exist_ok=True)
    src = pathlib.Path(a.src)
    src = src if src.is_absolute() else ROOT / src
    schema = json.loads((src / "label_schema.json").read_text(encoding="utf-8"))
    real_schema = DATASETS["real"] / "schema.json"
    if real_schema.exists():
        (out / "schema.json").write_text(real_schema.read_text(encoding="utf-8"), encoding="utf-8")
    else:                                       # e.g. on a machine without the real data
        cargo = [f if f != "SizeClean" else "SizeClean{Amount, PlusPercentage, MinusPercentage}"
                 for f in schema["cargo"]]
        (out / "schema.json").write_text(json.dumps({"cargo": cargo, "tonnage": schema["tonnage"]}, indent=1),
                                         encoding="utf-8")

    examples = {}
    for split in schema["splits"]:
        rows = read_jsonl(src / f"{split}.jsonl")
        examples[split] = [{
            "id": r["id"], "sender": r["meta"]["house"], "medium": "email",
            "category": r["labels"]["category"], "input": clean_text(r["email"]),
            "target": json.dumps(strip_nulls(r["labels"]), ensure_ascii=False, separators=(",", ":")),
        } for r in rows]
        write_jsonl(out / f"{split}.jsonl", examples[split])
        cats = Counter(e["category"] for e in examples[split])
        print(f"{split:8s} {len(rows):5d} rows  {schema['splits'][split]:8s} pool  "
              + "  ".join(f"{c} {n}" for c, n in sorted(cats.items())))

    try:
        from transformers import AutoTokenizer
        cfg = load_config(a.config)
        tok = AutoTokenizer.from_pretrained(cfg["model"])
    except Exception as e:                      # token stats are a nice-to-have
        print(f"\n(token lengths skipped: {e})")
        return
    system = system_prompt(cfg.get("prompt", "full"), "mock")
    lens = np.array([len(tok.apply_chat_template(chat(system, e["input"], e["target"]), tokenize=True))
                     for e in examples["train"]])
    for limit in sorted({2048, 4096, cfg["max_seq_len"]}):
        print(f"train tokens ({cfg['model']}): median {int(np.median(lens))}, p90 {int(np.percentile(lens, 90))}; "
              f"{(lens > limit).mean():.1%} over max_seq_len {limit}")


if __name__ == "__main__":
    main()
