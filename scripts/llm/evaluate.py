#!/usr/bin/env python3
"""Score predictions against the reference extraction and log them to results.csv.

    python scripts/llm/evaluate.py zeroshot-Qwen2.5-0.5B-Instruct qwen05-v1
    python scripts/llm/evaluate.py qwen05-v1 --fields          # every field, not just the extremes
    python scripts/llm/evaluate.py q7-mock --split test_iid     # mock: names seen in training
    python scripts/llm/evaluate.py q7-mock --by category        # scores per category

Each argument is a run folder under output/llm/ (or a predictions .jsonl path).
The reference data (real or mock) is read from the run's run.json, written by
predict.py; --data overrides it. Only messages present in the predictions are
scored, so a --limit run is compared on its own subset - compare runs on the
same messages.

Metrics
  json valid      output parses as {"category", "items": [...]}
  category        accuracy and macro-F1 (an invalid answer counts as wrong)
  item count      share of messages with as many items as the reference
  fields          precision / recall / F1 over (field, value) pairs. Items are
                  matched one-to-one to the reference by most shared pairs;
                  values compare after lower-casing and whitespace clean-up,
                  numbers by value (26000 == 26000.0). A missing field = null.
                  The 95% interval comes from resampling the messages (bootstrap),
                  because a test set of ~85 messages gives noisy scores.

The reference is the labelling LLM's output, not a human's - these scores
measure agreement with it.
"""
import argparse, csv, datetime, json, pathlib, random
from collections import Counter, defaultdict

from common import LLM_OUT, read_jsonl, read_run_info, read_split, strip_nulls


def norm(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, (int, float)):
        return str(int(v)) if float(v).is_integer() else str(round(float(v), 4))
    if isinstance(v, list):
        return " | ".join(sorted(norm(x) for x in v))
    return " ".join(str(v).split()).lower().strip(" .,;")


def pairs(item):
    """{"SizeClean": {"Amount": 1}} -> {("SizeClean.Amount", "1")}, nulls dropped."""
    out = set()
    for k, v in strip_nulls(item).items():
        if isinstance(v, dict):
            out |= {(f"{k}.{k2}", norm(v2)) for k2, v2 in v.items()}
        elif norm(v) != "":
            out.add((k, norm(v)))
    return out


def match(gold, pred):
    """Greedy one-to-one item matching by shared pairs -> list of (gold, pred|None)."""
    g, p = [pairs(i) for i in gold], [pairs(i) for i in pred]
    cand = sorted(((len(a & b), i, j) for i, a in enumerate(g) for j, b in enumerate(p)), reverse=True)
    used_g, used_p, out = set(), set(), []
    for n, i, j in cand:
        if n and i not in used_g and j not in used_p:
            used_g.add(i); used_p.add(j); out.append((g[i], p[j]))
    out += [(g[i], set()) for i in range(len(g)) if i not in used_g]
    out += [(set(), p[j]) for j in range(len(p)) if j not in used_p]
    return out


def f1(tp, fp, fn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def bootstrap_f1(per_msg, n_boot=1000, seed=0):
    """95% interval of micro field F1 over resampled messages."""
    rng = random.Random(seed)
    scores = []
    for _ in range(n_boot):
        tp = fp = fn = 0
        for _ in range(len(per_msg)):
            a, b, c = per_msg[rng.randrange(len(per_msg))]
            tp += a; fp += b; fn += c
        scores.append(f1(tp, fp, fn)[2])
    scores.sort()
    return scores[int(0.025 * n_boot)], scores[int(0.975 * n_boot) - 1]


def evaluate(pred_path, gold):
    preds = read_jsonl(pred_path)
    labels = sorted({g["category"] for g in gold.values()})
    s = Counter()
    per_field = {}                                   # field -> Counter(tp, fp, fn)
    per_msg = []                                     # (tp, fp, fn) per message, for the bootstrap
    by_cat = defaultdict(Counter)                    # gold category -> Counter
    cat_true, cat_pred = [], []
    for p in preds:
        g = gold[p["id"]]
        ref = json.loads(g["target"])
        out = p["parsed"] or {"category": "INVALID", "items": []}
        s["n"] += 1
        s["valid"] += p["parsed"] is not None
        s["truncated"] += bool(p.get("truncated_input"))
        s["seconds"] += p.get("seconds", 0)
        cat_true.append(ref["category"]); cat_pred.append(out["category"])
        s["count_ok"] += len(out["items"]) == len(ref["items"])
        m = Counter()
        for gp, pp in match(ref["items"], out["items"]):
            for kind, keys in (("tp", gp & pp), ("fn", gp - pp), ("fp", pp - gp)):
                for k, _ in keys:
                    per_field.setdefault(k, Counter())[kind] += 1
                    s[kind] += 1
                    m[kind] += 1
        per_msg.append((m["tp"], m["fp"], m["fn"]))
        c = by_cat[ref["category"]]
        c.update(m)
        c["n"] += 1
        c["category_ok"] += out["category"] == ref["category"]

    n = s["n"]
    acc = sum(t == q for t, q in zip(cat_true, cat_pred)) / n
    macro = sum(f1(sum(t == c == q for t, q in zip(cat_true, cat_pred)),
                   sum(q == c != t for t, q in zip(cat_true, cat_pred)),
                   sum(t == c != q for t, q in zip(cat_true, cat_pred)))[2]
                for c in labels) / len(labels)
    fp_, fr_, ff_ = f1(s["tp"], s["fp"], s["fn"])
    lo, hi = bootstrap_f1(per_msg)
    return {
        "n": n, "json_valid": s["valid"] / n, "category_acc": acc, "category_macro_f1": macro,
        "item_count_exact": s["count_ok"] / n, "field_precision": fp_, "field_recall": fr_,
        "field_f1": ff_, "field_f1_lo": lo, "field_f1_hi": hi,
        "sec_per_msg": s["seconds"] / n, "truncated_inputs": s["truncated"],
    }, per_field, Counter(cat_true), by_cat


def append_log(log, row):
    """Append to results.csv; if the columns changed, rewrite it with the union of columns."""
    old_rows, old_cols = [], []
    if log.exists():
        with log.open(encoding="utf-8", newline="") as f:
            r = csv.DictReader(f, delimiter=";")
            old_cols, old_rows = list(r.fieldnames or []), list(r)
    cols = old_cols + [c for c in row if c not in old_cols]
    if cols != old_cols:
        with log.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, cols, delimiter=";")
            w.writeheader()
            w.writerows(old_rows)
    with log.open("a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, cols, delimiter=";").writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default="test", choices=["test", "val", "test_iid"])
    ap.add_argument("--data", help="real | mock (default: from the run's run.json, else real)")
    ap.add_argument("--fields", action="store_true", help="show F1 for every field")
    ap.add_argument("--by", choices=["category"], help="also show scores per gold category")
    ap.add_argument("--no-log", action="store_true", help="do not append to results.csv")
    a = ap.parse_args()

    golds = {}
    log = LLM_OUT / "results.csv"
    rows = []
    for run in a.runs:
        path = pathlib.Path(run)
        if path.suffix != ".jsonl":            # a run name ("Qwen2.5-..." has a dot, so check the suffix)
            path = LLM_OUT / run / f"predictions_{a.split}.jsonl"
        info = read_run_info(path.parent)
        data = a.data or info.get("data", "real")
        if data not in golds:
            golds[data] = {g["id"]: g for g in read_split(data, a.split)}
        m, per_field, cats, by_cat = evaluate(path, golds[data])
        name = path.parent.name
        rows.append((name, m))

        print(f"\n=== {name}  ({m['n']} {data}/{a.split} messages: "
              + ", ".join(f"{c} {k}" for c, k in sorted(cats.items())) + ")")
        print(f"  json valid        {m['json_valid']:.1%}")
        print(f"  category          accuracy {m['category_acc']:.1%}   macro-F1 {m['category_macro_f1']:.3f}")
        print(f"  item count exact  {m['item_count_exact']:.1%}")
        print(f"  fields            P {m['field_precision']:.3f}  R {m['field_recall']:.3f}  "
              f"F1 {m['field_f1']:.3f}  (95% CI {m['field_f1_lo']:.3f}-{m['field_f1_hi']:.3f})")
        if a.by:
            for c, k in sorted(by_cat.items()):
                print(f"    {c:20s} n={k['n']:4d}  category acc {k['category_ok'] / k['n']:.1%}  "
                      f"field F1 {f1(k['tp'], k['fp'], k['fn'])[2]:.3f}")
        print(f"  speed             {m['sec_per_msg']:.1f} s/message"
              + (f"   ({m['truncated_inputs']} inputs truncated)" if m["truncated_inputs"] else ""))
        scored = sorted(((f1(c["tp"], c["fp"], c["fn"])[2], k, c["tp"] + c["fn"])
                         for k, c in per_field.items() if c["tp"] + c["fn"] >= 5), reverse=True)
        if scored:
            show = scored if a.fields else scored[:5] + ([None] if len(scored) > 10 else []) + scored[-5:]
            print("  field F1 (reference count)" + ("" if a.fields else ": best 5 / worst 5"))
            for x in dict.fromkeys(show):       # dedupe while keeping order
                print("    ..." if x is None else f"    {x[1]:27s} {x[0]:.3f}  ({x[2]})")

        if a.no_log:
            continue
        append_log(log, {"date": datetime.datetime.now().isoformat(timespec="minutes"), "run": name,
                         "split": a.split, **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()},
                         "data": data, "trained_on": info.get("trained_on") or "", "model": info.get("model", ""),
                         "seed": "" if info.get("seed") is None else info["seed"]})

    if len(rows) > 1:
        keys = ["json_valid", "category_acc", "category_macro_f1", "item_count_exact", "field_f1"]
        print("\n" + "run".ljust(36) + "".join(k[:14].rjust(16) for k in keys))
        for name, m in rows:
            print(name[:36].ljust(36) + "".join(f"{m[k]:16.3f}" for k in keys))
    if not a.no_log:
        print(f"\nlogged to {log.relative_to(LLM_OUT.parent.parent)}")


if __name__ == "__main__":
    main()
