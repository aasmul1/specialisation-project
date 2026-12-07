#!/usr/bin/env python3
"""Embed every distinct cleaned message with Qwen3-Embedding and find each one's nearest neighbours.

    bash idun/submit.sh 03:00:00 embed python scripts/embed_messages.py
    python scripts/embed_messages.py --model Qwen/Qwen3-Embedding-0.6B --run qwen3e-0.6b   # smaller, faster

Input: <data>/clean/messages_all.parquet (clean_raw.py --all). One embedding per distinct text (its h),
so the ~half of the messages that are copies cost nothing.

Model: Qwen3-Embedding-4B (Apache-2.0; MTEB multilingual 69.5, against 63.2 for multilingual-e5-large-instruct
and 59.6 for BGE-M3), used as its model card shows: left padding, last-token pooling, L2 normalisation.
Only the first --dim of its 2560 dimensions are kept (it is trained for that - Matryoshka - and re-normalised).
Every text gets the same instruction, because texts are compared with texts (a symmetric task), and is cut
to --max-tokens. Then the --k nearest neighbours of every text by cosine similarity, in blocks on the GPU.

Writes <data>/embed/<run>/
  units.parquet               row (index into the arrays), h, n_messages
  emb.npy                     float16, texts x dim, unit length
  knn_idx.npy, knn_sim.npy    int32 / float16, texts x k, most similar first, the text itself left out
  shards/                     partial embeddings; a job that is stopped continues from them
Prints counts and speed only. The model is downloaded once on a login node (jobs are offline):
  source idun/env.sh && HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-4B')"
"""
import argparse, os, pathlib, time

import duckdb
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from profile_raw import DATA, lit

INSTRUCTION = ("Represent this ship-broking e-mail by its business content: what is offered or requested, "
               "vessels, cargoes, ports, dates and terms")


def log(msg, t0=[time.time()]):
    print(f"[{(time.time() - t0[0]) / 60:5.1f} min] {msg}", flush=True)


def batches(lengths, budget):
    """Index batches of texts sorted by length, each at most `budget` padded tokens."""
    order = np.argsort(lengths)
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


@torch.inference_mode()
def embed(texts, tok, model, dim, max_tokens, budget, device):
    lengths = np.array([len(x) for x in tok(texts, truncation=True, max_length=max_tokens)["input_ids"]])
    out = np.zeros((len(texts), dim), np.float16)
    for b in batches(lengths, budget):
        enc = tok([texts[i] for i in b], padding=True, truncation=True, max_length=max_tokens,
                  return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state[:, -1]               # left padding: the last position is the last token
        h = F.normalize(F.normalize(h.float(), dim=1)[:, :dim], dim=1)
        out[b] = h.cpu().numpy().astype(np.float16)
    return out, int((lengths >= max_tokens).sum())


@torch.inference_mode()
def knn(emb, k, device, block=4096):
    """k nearest neighbours by cosine (dot product of unit vectors), self excluded."""
    E = torch.from_numpy(emb).to(device)
    idx = np.zeros((len(emb), k), np.int32)
    sim = np.zeros((len(emb), k), np.float16)
    for s in range(0, len(emb), block):
        S = E[s:s + block] @ E.T
        S[torch.arange(S.shape[0]), torch.arange(s, s + S.shape[0])] = -2   # not its own neighbour
        v, i = S.float().topk(k, dim=1)
        idx[s:s + block], sim[s:s + block] = i.cpu().numpy(), v.cpu().numpy()
    return idx, sim


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DATA)
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-4B")
    ap.add_argument("--run", default="", help="folder under <data>/embed/ (default: from the model name)")
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--batch-tokens", type=int, default=32_768, help="padded tokens per batch")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--shard", type=int, default=50_000)
    ap.add_argument("--limit", type=int, default=0, help="embed only the first N texts (trial)")
    ap.add_argument("--instruction", default=INSTRUCTION)
    a = ap.parse_args()
    os.umask(0o007)                                  # new files: project group only
    run = a.run or a.model.split("/")[-1].lower().replace("qwen3-embedding-", "qwen3e-")
    out = a.data / "embed" / run
    (out / "shards").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    units = duckdb.execute(f"""SELECT h, any_value(text ORDER BY id) AS text, count(*) AS n_messages
                               FROM read_parquet({lit(a.data / 'clean' / 'messages_all.parquet')})
                               GROUP BY h ORDER BY h""").df()
    if a.limit:
        units = units.head(a.limit)
    units["row"] = np.arange(len(units))
    log(f"{len(units):,} distinct texts ({units.n_messages.sum():,} messages); model {a.model}, dim {a.dim}, "
        f"max {a.max_tokens} tokens, device {device}")

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModel.from_pretrained(a.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model.to(device).eval()
    prompt = lambda t: f"Instruct: {a.instruction}\nQuery:{t}"
    cut, t_start = 0, time.time()
    for s in range(0, len(units), a.shard):
        f = out / "shards" / f"emb_{s:08d}.npy"
        if f.exists():
            continue
        e, c = embed([prompt(t) for t in units.text.iloc[s:s + a.shard]], tok, model, a.dim, a.max_tokens,
                     a.batch_tokens, device)
        np.save(f, e)
        cut += c
        done = min(s + a.shard, len(units))
        log(f"embedded {done:,} of {len(units):,} ({done / max(time.time() - t_start, 1):.0f} texts/s this run)")
    emb = np.vstack([np.load(out / "shards" / f"emb_{s:08d}.npy") for s in range(0, len(units), a.shard)])
    np.save(out / "emb.npy", emb)
    duckdb.from_df(units[["row", "h", "n_messages"]]).write_parquet(str(out / "units.parquet"))
    log(f"embeddings {emb.shape}; texts cut at {a.max_tokens} tokens this run: {cut:,}")

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    idx, sim = knn(emb, min(a.k, len(emb) - 1), device)
    np.save(out / "knn_idx.npy", idx)
    np.save(out / "knn_sim.npy", sim)
    q = np.quantile(sim[:, 0].astype(float), [0.1, 0.5, 0.9])
    log(f"{a.k} nearest neighbours; similarity to the nearest: p10 {q[0]:.3f} p50 {q[1]:.3f} p90 {q[2]:.3f}")
    print(f"wrote {out}/ (units.parquet, emb.npy, knn_idx.npy, knn_sim.npy)")


if __name__ == "__main__":
    main()
