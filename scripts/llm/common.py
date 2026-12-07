"""Shared pieces of the LLM pipeline: paths, config, prompt, model loading, JSON."""
import os
os.environ.setdefault("USE_TF", "0")       # the global TensorFlow install crashes on import
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
DATASETS = {                                # SFT folders, all in the same row format
    "real": ROOT / "data" / "sft",          # build_sft_data.py  (example_data_llm.tsv)
    "mock": ROOT / "data" / "sft_mock",     # build_mock_sft.py  (generate_mock_broker_emails.py)
}
SFT_DIR = DATASETS["real"]
MODELS_DIR = ROOT / "models"
LLM_OUT = ROOT / "output" / "llm"
sys.path.insert(0, str(ROOT / "scripts"))   # for dataset.py

for stream in (sys.stdout, sys.stderr):    # Windows consoles default to cp1252
    try:
        stream.reconfigure(encoding="utf-8")
    except AttributeError:
        pass


def load_config(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    return cfg


def sft_dir(data="real"):
    if data not in DATASETS:
        raise SystemExit(f"unknown dataset {data!r}; choose from {', '.join(DATASETS)}")
    return DATASETS[data]


def read_split(data, split):
    path = sft_dir(data) / f"{split}.jsonl"
    if not path.exists():
        builder = "build_mock_sft.py" if data == "mock" else "build_sft_data.py"
        raise SystemExit(f"{path} not found - run scripts/llm/{builder} first")
    return read_jsonl(path)


def read_run_info(run_dir):
    """output/llm/<run>/run.json: what a prediction run used (model, adapter, data, seed)."""
    path = pathlib.Path(run_dir) / "run.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_run_info(run_dir, **info):
    path = pathlib.Path(run_dir) / "run.json"
    merged = {**read_run_info(run_dir), **info}
    path.write_text(json.dumps(merged, indent=1, ensure_ascii=False), encoding="utf-8")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ prompt ---
URL = re.compile(r"\[?(?:https?://|www\.)[^\s\]>]+\]?")


def clean_text(text):
    """Shrink a message without losing anything the answer needs.

    Outlook "safelinks" alone are hundreds of tokens each and no target field
    ever contains a URL; blank-line runs and padding spaces carry nothing
    either. Takes the median example from ~1370 to ~900 tokens.
    """
    text = URL.sub("<url>", text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\s*\n\s*(\n\s*)+", "\n\n", text)
    return text.strip()


def system_prompt(style="full", data="real"):
    """Instruction for the model; `style` comes from the config's `prompt` key.

    full   names the categories and every field (~290 tokens). Needed for a
           zero-shot run, where the model has never seen an example.
    short  one line (~40 tokens). A fine-tuned model learns the fields from the
           examples, and leaving the list out makes every example ~25% cheaper.

    The field list comes from the dataset's schema.json; build_mock_sft.py copies
    the real one, so both datasets get the same instruction.
    """
    if style == "short":
        return ('Extract this shipbroking message as JSON: {"category": CARGO | TONNAGE | '
                'TONNAGE_AND_CARGO, "items": [one object per cargo or ship]}.')
    schema = json.loads((sft_dir(data) / "schema.json").read_text(encoding="utf-8"))
    return (
        "You read shipbroking messages (e-mails and Teams chats) and extract them as JSON.\n"
        "category is one of: CARGO (a cargo order looking for a ship), TONNAGE (a ship "
        "open for business), TONNAGE_AND_CARGO (both in one message).\n"
        "items has one object per cargo or ship in the message.\n"
        f"Cargo fields: {', '.join(schema['cargo'])}.\n"
        f"Tonnage fields: {', '.join(schema['tonnage'])}.\n"
        "Leave out fields the message does not give. Reply with JSON only, in the form "
        '{"category": "...", "items": [...]}.'
    )


def chat(system, text, answer=None):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


# ------------------------------------------------------------------- model ---
def load_model(cfg, adapter=None, for_training=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"dtype": getattr(torch, cfg.get("dtype", "float32"))}
    if cfg.get("quantize") == "4bit":         # GPU only; imported here so CPU runs never need it
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=kwargs["dtype"])
    if torch.cuda.is_available():
        # the whole model on the job's GPU. "auto" would quietly put it on the CPU if the GPU
        # looks full when loading, and a job then runs for hours without using the GPU.
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], **kwargs)
    if torch.cuda.is_available():
        devices = {p.device.type for p in model.parameters()}
        if devices != {"cuda"}:
            raise SystemExit(f"model is on {devices}, not only the GPU - stopping instead of running on the CPU")
        free, total = torch.cuda.mem_get_info()
        print(f"model on {torch.cuda.get_device_name(0)}; GPU memory free after loading: {free / 2**30:.1f} of {total / 2**30:.1f} GiB")

    if for_training and cfg.get("quantize"):  # before any adapter is attached
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=for_training)
    return model, tok


# -------------------------------------------------------------------- JSON ---
def strip_nulls(x):
    """Drop null fields recursively - the model is taught to leave them out."""
    if isinstance(x, dict):
        return {k: strip_nulls(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [strip_nulls(v) for v in x]
    return x


def parse_answer(raw):
    """Model output -> ({"category", "items"}, None) or (None, reason)."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:                                  # tolerate ```json ... ``` wrapping
        text = fence.group(1).strip()
    start = text.find("{")
    if start < 0:
        return None, "no JSON object"
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as e:
        return None, f"invalid JSON ({e.msg})"
    if not isinstance(obj, dict) or "category" not in obj:
        return None, "missing category"
    items = obj.get("items", [])
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return None, "items is not a list"
    return {"category": obj["category"], "items": [i for i in items if isinstance(i, dict)]}, None
