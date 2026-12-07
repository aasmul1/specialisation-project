#!/usr/bin/env python3
"""Compare the classifier runs of train_clean_classifier.py - scores only, safe to share.

    python scripts/clf_report.py                    # every run in <data>/models/, side by side
    python scripts/clf_report.py clf-main --detail  # one run: per class, confusion matrix, and test
                                                    # by company seen/new, department, medium, month

Reads <data>/models/<run>/metrics.json only, so it is light enough for a login node.
"""
import argparse, json, pathlib

from profile_raw import DATA

SETS = ("val", "test", "test_time")


def f(x):
    return "-" if x is None else f"{x:.4f}"


def overview(runs):
    print("macro-F1 per eval set (agreement with the LLM label); co. seen / new = test, company in train or not")
    print(f"{'run':<14} {'split':<13} {'train':>9}  {'model':<27}" + "".join(f"{s:>11}" for s in SETS)
          + f"{'co. seen':>10}{'co. new':>9}{'AUC test':>10}")
    for run, m in runs:
        for name, mm in m["models"].items():
            e = mm.get("eval", {})
            by = e.get("test by domain_seen", {})
            print(f"{run:<14} {m.get('split_column', ''):<13} {m.get('n_train', 0):>9,}  {name[:27]:<27}"
                  + "".join(f"{f(e[s]['macro_f1']) if s in e else '-':>11}" for s in SETS)
                  + f"{f(by['True']['macro_f1']) if 'True' in by else '-':>10}"
                  + f"{f(by['False']['macro_f1']) if 'False' in by else '-':>9}"
                  + f"{f(e['test'].get('roc_auc')) if 'test' in e else '-':>10}")


def detail(run, m):
    print(f"== {run}: split {m['split_column']}, {m['n_train']:,} training messages, texts cut to {m['max_chars']} characters")
    for name, mm in m["models"].items():
        if "eval" not in mm or name.startswith("always"):
            continue
        e = mm["eval"]
        extra = ", ".join(f"{k} {v}" for k, v in mm.items() if k != "eval")
        print(f"\n-- {name}" + (f" ({extra})" if extra else ""))
        for s in SETS:
            r = e[s]
            pc = r["per_class"]
            cm = next(v for k, v in r.items() if k.startswith("confusion"))
            print(f"  {s:<10} n {r['n']:>7,}  acc {r['accuracy']:.4f}  macro-F1 {r['macro_f1']:.4f}  AUC {f(r['roc_auc'])}"
                  f"  | CARGO P {pc['CARGO']['precision']:.3f} R {pc['CARGO']['recall']:.3f}"
                  f"  TONNAGE P {pc['TONNAGE']['precision']:.3f} R {pc['TONNAGE']['recall']:.3f}"
                  f"  | LLM CARGO -> {cm[0][1]:,} called TONNAGE, LLM TONNAGE -> {cm[1][0]:,} called CARGO")
        for key in ("test by domain_seen", "test by department", "test by medium", "test_time by month"):
            parts = e.get(key, {})
            label = {"True": "company seen in train", "False": "company new"}
            cells = [f"{label.get(k, k)} {r['macro_f1']:.4f} (n {r['n']:,})" for k, r in sorted(parts.items())]
            print(f"  {key:<20} " + "   ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*", help="run names (default: all)")
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    root = a.data / "models"
    paths = [root / r / "metrics.json" for r in a.runs] if a.runs else sorted(root.glob("*/metrics.json"))
    runs = []
    for p in paths:
        if p.exists():
            runs.append((p.parent.name, json.loads(p.read_text())))
        else:
            print(f"!! {p} missing - the run did not finish (time limit?) or the name is wrong")
    if not runs:
        raise SystemExit(f"no metrics.json under {root}")
    for run, m in runs:
        if a.detail:
            detail(run, m)
            print()
    if not a.detail or len(runs) > 1:
        overview(runs)


if __name__ == "__main__":
    main()
