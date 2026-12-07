#!/usr/bin/env python3
"""Let a model extract the test messages, writing one JSON line per message.

    python scripts/llm/predict.py --config configs/tiny.yaml                # zero-shot baseline (real data)
    python scripts/llm/predict.py --config configs/tiny.yaml --data mock    # zero-shot on the mock data
    python scripts/llm/predict.py --adapter models/smol135-v1               # fine-tuned model
    python scripts/llm/predict.py --adapter models/smol135-v1 --limit 5     # quick look
    python scripts/llm/predict.py --adapter models/q7-mock --split test_iid # mock: seen names
    python scripts/llm/predict.py --adapter models/q7-mock --data real      # mock-trained model on real test

With --adapter, the settings saved next to the adapter at training time are
used (model, prompt style, lengths, dataset), so prediction always matches
training; --config overrides them. Without --adapter the untrained base model
is run with the full instruction - the baseline that shows what fine-tuning adds.

Output: output/llm/<run>/predictions_<split>.jsonl and run.json (model, adapter,
data, seed - read by evaluate.py). <run> is the adapter's folder name,
"<adapter>-on-<data>" when it is run on another dataset than it was trained on,
or "zeroshot-<model>[-<data>]". Lines are written as they finish, so an
interrupted run keeps what it has; --resume continues it.

predict.batch_size in the config sets how many messages are generated together
(1 on a CPU; 8-16 on an A100). Decoding is greedy, so the answers do not depend on it.
"""
import argparse, json, pathlib, time

from common import (LLM_OUT, chat, load_config, load_model, parse_answer, read_split, system_prompt,
                    write_run_info)


def lock(f):
    """Exclusive lock on the open output file; released automatically when the process ends.

    Linux only (IDUN). On Windows there is no fcntl and the check is skipped."""
    try:
        import fcntl
    except ImportError:
        return
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"another predict run is already writing {f.name} - let it finish or scancel it")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="default: the config saved with --adapter")
    ap.add_argument("--adapter", help="models/<run> folder written by train_sft.py")
    ap.add_argument("--data", help="real | mock (default: the adapter's training data, else the config's, else real)")
    ap.add_argument("--split", default="test", choices=["test", "val", "test_iid"])
    ap.add_argument("--limit", type=int, help="first N messages (default: predict.limit in config)")
    ap.add_argument("--batch-size", type=int, help="override predict.batch_size")
    ap.add_argument("--run", help="output folder name under output/llm/")
    ap.add_argument("--resume", action="store_true", help="skip messages already in the output")
    a = ap.parse_args()

    import torch

    if not (a.config or a.adapter):
        ap.error("give --config (zero-shot) or --adapter (fine-tuned model)")
    cfg = load_config(a.config or pathlib.Path(a.adapter) / "config.yaml")
    trained = load_config(pathlib.Path(a.adapter) / "config.yaml") if a.adapter else {}
    trained_on = trained.get("data", "real") if a.adapter else None
    data = a.data or trained_on or cfg.get("data", "real")
    p = cfg["predict"]
    batch_size = a.batch_size or p.get("batch_size", 1)
    if a.run:
        run = a.run
    elif a.adapter:
        run = pathlib.Path(a.adapter).name + ("" if data == trained_on else f"-on-{data}")
    else:
        run = "zeroshot-" + cfg["model"].split("/")[-1] + ("" if data == "real" else f"-{data}")
    out = LLM_OUT / run / f"predictions_{a.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    # Lock the output first: two runs writing the same file (e.g. a job submitted twice) corrupt it.
    f = out.open("a+", encoding="utf-8")
    lock(f)
    kept = []
    if a.resume:
        f.seek(0)
        for line in f:
            try:
                kept.append(json.loads(line))
            except json.JSONDecodeError:          # a line cut off when a job was killed mid-write
                pass
    f.seek(0)
    f.truncate()
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    f.flush()
    rows = read_split(data, a.split)[:a.limit or p.get("limit")]
    done = {r["id"] for r in kept}
    todo = [r for r in rows if r["id"] not in done]

    model, tok = load_model(cfg, adapter=a.adapter)
    model.eval()
    tok.padding_side = "left"                  # batched generation continues from the right end
    # an untrained model only knows the fields if the instruction lists them
    system = system_prompt(cfg.get("prompt", "full") if a.adapter else "full", data)
    # tokens left for the prompt; GPU configs may allow longer inputs than training used
    room = p.get("max_prompt_tokens") or cfg["max_seq_len"] - p["max_new_tokens"]
    write_run_info(out.parent, model=cfg["model"], adapter=a.adapter, data=data, trained_on=trained_on,
                   seed=trained.get("seed"), init_adapter=trained.get("init_adapter"),
                   max_train=trained.get("max_train"), config=cfg.get("base_config", cfg["_path"]))
    print(f"{run}: {len(todo)} {data}/{a.split} messages -> {out} (batch {batch_size})")

    def encode(text):
        ids = tok.apply_chat_template(chat(system, text), add_generation_prompt=True)
        return list(ids["input_ids"] if isinstance(ids, dict) else ids)

    def prompt_ids(text):
        ids = encode(text)
        if len(ids) <= room:
            return ids, False
        over = len(ids) - room                 # cut the message, keep the instructions
        body = tok(text, add_special_tokens=False)["input_ids"]
        return encode(tok.decode(body[:max(len(body) - over, 0)])), True

    n_done = 0
    with f:
        for b in range(0, len(todo), batch_size):
            batch = todo[b:b + batch_size]
            prompts = [prompt_ids(r["input"]) for r in batch]
            width = max(len(ids) for ids, _ in prompts)
            input_ids = torch.tensor([[tok.pad_token_id] * (width - len(ids)) + ids for ids, _ in prompts])
            mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids, _ in prompts])
            start = time.time()
            with torch.no_grad():
                gen = model.generate(input_ids.to(model.device), attention_mask=mask.to(model.device),
                                     max_new_tokens=p["max_new_tokens"], do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            secs = (time.time() - start) / len(batch)
            for r, (ids, truncated), g in zip(batch, prompts, gen[:, width:]):
                raw = tok.decode(g, skip_special_tokens=True)
                parsed, error = parse_answer(raw)
                n_new = int((g != tok.pad_token_id).sum())
                f.write(json.dumps({"id": r["id"], "raw": raw, "parsed": parsed, "error": error,
                                    "truncated_input": truncated, "seconds": round(secs, 1),
                                    "new_tokens": n_new}, ensure_ascii=False) + "\n")
                n_done += 1
                got = parsed["category"] if parsed else f"✗ {error}"
                print(f"[{n_done}/{len(todo)}] {secs:5.1f}s  expected {r['category']:17s} got {got}")
            f.flush()


if __name__ == "__main__":
    main()
