#!/usr/bin/env python3
"""Supervised fine-tuning (LoRA) of an open-source chat model on the SFT examples.

    python scripts/llm/train_sft.py --config configs/tiny.yaml  --run tiny-test --max-train 20
    python scripts/llm/train_sft.py --config configs/local.yaml --run qwen05-v1
    python scripts/llm/train_sft.py --config configs/idun-qwen7b.yaml --data mock --run q7-mock
    python scripts/llm/train_sft.py --config configs/idun-qwen7b.yaml --data real --run q7-mock2real \\
        --init-adapter models/q7-mock          # continue from the mock-trained adapter

Only small LoRA adapter matrices are trained; the base model stays frozen. The
loss is computed on the answer (the JSON) only, never on the system prompt or
the message itself - the model learns to write the extraction, not to
reproduce e-mails. Examples longer than max_seq_len are left out.

--data picks the SFT folder (real: data/sft, mock: data/sft_mock; default: the
config's `data`, else real). --max-train N uses a random N training rows (for
learning curves), --seed changes that sample and the training order.

Saves to models/<run>/: the adapter, config.yaml (the settings actually used,
including data, seed and init_adapter) and train_log.json.
"""
import argparse, json, random, shutil, time

import yaml

from common import MODELS_DIR, chat, load_config, load_model, read_split, system_prompt


def tokenize(examples, tok, max_len, system):
    """Chat-format each example; labels are -100 (ignored) everywhere but the answer."""
    out, skipped = [], 0
    for e in examples:
        prompt = tok.apply_chat_template(chat(system, e["input"]), tokenize=True,
                                         add_generation_prompt=True)
        full = tok.apply_chat_template(chat(system, e["input"], e["target"]), tokenize=True)
        if full[:len(prompt)] != prompt:
            raise SystemExit("chat template does not put the prompt first - unsupported model")
        if len(full) > max_len:
            skipped += 1
            continue
        out.append({"input_ids": full, "labels": [-100] * len(prompt) + full[len(prompt):]})
    return out, skipped


def collate(pad_id):
    import torch

    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda seq, v: seq + [v] * (n - len(seq))
        return {
            "input_ids": torch.tensor([pad(b["input_ids"], pad_id) for b in batch]),
            "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
        }
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True, help="name of the output folder under models/")
    ap.add_argument("--data", help="dataset: real | mock (default: config's `data`, else real)")
    ap.add_argument("--max-train", type=int, help="use a random N training examples")
    ap.add_argument("--seed", type=int, default=0, help="sample/order of training rows and LoRA init")
    ap.add_argument("--epochs", type=float, help="override train.epochs from the config")
    ap.add_argument("--init-adapter", help="models/<run> to continue training from (e.g. mock -> real)")
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    cfg = load_config(a.config)
    cfg["data"] = a.data or cfg.get("data", "real")
    cfg["seed"], cfg["max_train"], cfg["init_adapter"] = a.seed, a.max_train, a.init_adapter
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    t, lc = cfg["train"], cfg["lora"]
    out = MODELS_DIR / a.run
    set_seed(a.seed)
    model, tok = load_model(cfg, adapter=a.init_adapter, for_training=True)

    train_rows = read_split(cfg["data"], "train")
    random.Random(a.seed).shuffle(train_rows)  # file order may be by date; --max-train wants a fair sample
    train_rows = train_rows[:a.max_train]
    val_rows = read_split(cfg["data"], "val")[:t.get("max_val")]
    system = system_prompt(cfg.get("prompt", "full"), cfg["data"])
    train, skip_t = tokenize(train_rows, tok, cfg["max_seq_len"], system)
    val, skip_v = tokenize(val_rows, tok, cfg["max_seq_len"], system)
    print(f"{cfg['data']}: train {len(train)} examples ({skip_t} too long), val {len(val)} ({skip_v} too long)")

    if t.get("gradient_checkpointing"):     # saves memory, costs 2-3x time on a CPU
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if not a.init_adapter:                  # a loaded adapter is already trainable
        model = get_peft_model(model, LoraConfig(
            r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    gpu = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=t["epochs"],
        learning_rate=float(t["learning_rate"]),
        lr_scheduler_type="cosine",
        warmup_ratio=t["warmup_ratio"],
        per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        logging_steps=t["logging_steps"],
        eval_strategy="steps" if val else "no",
        eval_steps=t["eval_steps"],
        save_strategy="no",
        bf16=gpu and cfg.get("dtype") == "bfloat16",
        use_cpu=not gpu,
        group_by_length=True,               # fewer padding tokens per batch
        seed=a.seed,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val or None,
                      data_collator=collate(tok.pad_token_id))

    start = time.time()
    trainer.train()
    if val:
        print("final val loss", round(trainer.evaluate()["eval_loss"], 4))
    print(f"trained in {(time.time() - start) / 60:.1f} min")

    model.save_pretrained(out)
    tok.save_pretrained(out)
    saved = {k: v for k, v in cfg.items() if not k.startswith("_")}
    saved["base_config"] = cfg["_path"]
    (out / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
    (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    shutil.rmtree(out / "checkpoints", ignore_errors=True)
    print(f"adapter -> {out}")


if __name__ == "__main__":
    main()
