# Specialisation project – structured data from shipbroking e-mails

Code for the specialisation project (TDT4501, NTNU, autumn 2026) on extracting structured data from
shipbroking e-mails with open language models trained on labels from another language model.

**The data is not included.** The project uses about 800,000 messages from the shipbroker Fearnleys,
labelled by a commercial language model. The messages are confidential and were only processed on
NTNU's IDUN cluster. The scripts that read them expect the data under `data/` or on IDUN, and print
aggregate numbers only. The synthetic e-mails from `generate_mock_broker_emails.py` use the same label
format, so the extraction pipeline can be run without the real data.

**Glossaries.** Only the hand-written list (`glossaries/shipping_glossary.tsv`) is included. The
glossaries of the [Baltic Exchange](https://www.balticexchange.com/en/who-we-are/guide-to-modern-shipping/shipping-glossary.html)
and [Rickmers-Linie](https://www.rickmers-linie.com) are public sources that are not redistributed here. `scripts/rickmers_glossary.py`
rebuilds the Rickmers list from its PDF.

This repository is a snapshot of the code as used for the report.

### Scripts behind the report

| Report | Scripts |
|---|---|
| 4.1 The export | `scripts/profile_raw.py`, `scripts/inspect_raw.py` |
| 4.2 Cleaning | `scripts/clean_raw.py`, `scripts/email_clean.py` |
| 4.3–4.4 Categories, fields, values and trade shorthand | `scripts/eda_fields.py`, `scripts/annotate.py` |
| 4.5 Copies and templates | `scripts/near_dups.py`, `notebook/noise_meter.ipynb` (hand review) |
| 4.6 Consistency of the labels | `scripts/noise_meter.py` |
| 4.6.1 Classifiers and embedding neighbours | `scripts/clean_splits.py`, `scripts/train_clean_classifier.py`, `scripts/clf_report.py`, `scripts/embed_messages.py`, `scripts/embed_map.py` |
| 5 Baseline experiment | `scripts/llm/` (build, train, predict, evaluate), `configs/`, `idun/` |

The rest of this file is the working README from the project.

---

Tools for reading 1000 LLM-parsed shipbroking e-mails (cargo orders and vessel
positions): expand the trade abbreviations, attach glossary definitions, and
export the result as CSV or a browsable HTML viewer. Plus a pipeline that
fine-tunes open-source LLMs (Qwen2.5) to extract the messages as JSON, with a
synthetic dataset in the same format, runnable on a laptop and on IDUN.

## Layout

```
data/
  example_data_llm.tsv          raw dataset: 1000 messages + the LLM's parsed_result JSON (confidential)
  sft/                          real SFT examples (build_sft_data.py)
  mock/                         synthetic e-mails (generate_mock_broker_emails.py)
  sft_mock/                     synthetic SFT examples (build_mock_sft.py)
glossaries/
  shipping_glossary.tsv         hand-written abbreviations (term<TAB>meaning)
  baltic_glossary.tsv           extracted from the Baltic Exchange glossary page (not included)
  rickmers_glossary.tsv         built from the Rickmers PDF by rickmers_glossary.py (not included)
scripts/
  annotate.py                   expand abbreviations inline + add a per-message glossary
  rickmers_glossary.py          PDF -> glossaries/rickmers_glossary.tsv (needs pdftotext)
  tsv_to_csv.py                 TSV -> flat ';' CSVs for Excel (messages / cargoes / vessels)
  tsv_viewer.py                 TSV -> single-file HTML viewer with search and filters
  train_classifier.py           TF-IDF category classifier with sender-grouped cross-validation
  dataset.py                    shared loading (duplicates dropped) and the fixed split
  llm/                          open-source LLM fine-tuning pipeline - see below
generate_mock_broker_emails.py  synthetic e-mails in the real label format (stdlib only)
notebook/eda_mock_broker_emails.ipynb   EDA of the synthetic data, compared with the real data
configs/
  tiny.yaml / local.yaml        laptop (CPU): SmolLM2-135M / Qwen2.5-0.5B
  idun-qwen{0.5b,1.5b,3b,7b}.yaml   IDUN (A100): the Qwen2.5 size ladder; 7b is 4-bit QLoRA
idun/                           IDUN setup and Slurm job scripts - see "Running on IDUN"
output/                         everything here is generated and can be rebuilt
  example_data_llm_annotated.tsv/.csv/.html
  example_data_llm_messages.csv / _cargoes.csv / _vessels.csv
  misclassified.csv             messages the classifier got wrong
  llm/<run>/predictions_<split>.jsonl, run.json;  llm/results.csv
models/<run>/                   trained LoRA adapters + the config used (generated)
```

## Rebuilding

Run from this folder; the scripts find `data/`, `glossaries/` and `output/` on their own.

```
python scripts/rickmers_glossary.py      # only if the PDF parsing changes
python scripts/annotate.py --tsv-out output/example_data_llm_annotated.tsv --csv-out output/example_data_llm_annotated.csv
python scripts/tsv_viewer.py output/example_data_llm_annotated.tsv
python scripts/tsv_to_csv.py             # add --decimal-comma for Norwegian Excel
```

Quick lookups:

```
python scripts/annotate.py --define shinc        # what does a term mean?
python scripts/annotate.py --id <message-id>     # one message, annotated
python scripts/annotate.py --unknown             # frequent abbreviations not in any glossary
```

## Mock data (synthetic broker e-mails)

`generate_mock_broker_emails.py` writes labelled fake e-mails for practising extraction without
real data. The labels use **the real data's format** (`{"category", "items": [...]}` with the real
field names), so the same model, prompt and evaluator work on both, and a model can be pre-trained
on mock data and then fine-tuned on real data.

```
python generate_mock_broker_emails.py --n 5000 --seed 42          # data/mock/{train,val,test,test_iid}[.chat].jsonl
python generate_mock_broker_emails.py --n 5 --preview             # print a few
python generate_mock_broker_emails.py --n 500 --boilerplate none --out data/mock_short   # short e-mails
python scripts/llm/build_mock_sft.py                              # -> data/sft_mock/ for the LLM pipeline
```

- **Labels.** A raw field (`Size`, `Laycan`, `LoadingArea`, `OpenDate` …) is the text as written, typos
  and case included; its `…Clean` twin and fields without a twin are normalised. Only stated fields are
  present. Categories, items per e-mail and field fill rates follow the real data.
- **Lengths** follow the real data too. Each e-mail draws a target length from the real distribution
  (stored as percentiles only) and the deal is padded with signatures, disclaimers, forwarded/quoted
  threads and market comments until it reaches it.
- **Splits.** `val`/`test` use a held-out pool of senders, broker houses, charterers, vessel names and
  some ports that never appears in `train`. `test_iid` uses the train pool. Comparing the two shows how
  much a model reads values from the text and how much it recalls them from training.
- `notebook/eda_mock_broker_emails.ipynb` explores the result and compares it with the real data.

## LLM pipeline (supervised fine-tuning)

Teaches an open-source chat model to turn a message into `{"category": ..., "items": [...]}`, the
same shape as `parsed_result`. Only small LoRA adapters are trained. The scripts are the same for
every model (a config per model) and every dataset (`--data real|mock`):

| step | script | output |
|---|---|---|
| build examples | `build_sft_data.py` (real), `build_mock_sft.py` (mock) | `data/sft/`, `data/sft_mock/` |
| train | `train_sft.py --config C --data D --run NAME` | `models/NAME/` (adapter + the config used) |
| predict | `predict.py --adapter models/NAME [--split val\|test\|test_iid] [--data D]` | `output/llm/NAME/predictions_<split>.jsonl` |
| baseline | `predict.py --config C --data D` (untrained model, full instruction) | `output/llm/zeroshot-<model>[-mock]/` |
| score | `evaluate.py NAME [--split S] [--by category] [--fields]` | console + a row in `output/llm/results.csv` |

```
pip install -r requirements-llm.txt
python scripts/llm/build_sft_data.py                  # once: data/splits.csv + data/sft/*.jsonl
python scripts/llm/build_mock_sft.py                  # once: data/sft_mock/*.jsonl

# laptop smoke test (minutes)
python scripts/llm/train_sft.py --config configs/tiny.yaml --data mock --run smoke --max-train 20
python scripts/llm/predict.py   --adapter models/smoke --limit 5
python scripts/llm/evaluate.py  smoke
```

Details:

- `predict.py --adapter` uses the settings saved with the adapter (model, prompt, lengths, dataset).
  `--data` scores it on another dataset; the run is then called `<adapter>-on-<data>`.
- `train_sft.py --init-adapter models/X` continues training from adapter X (mock → real transfer);
  `--max-train N` uses a random N training rows (learning curves); `--seed` varies sample, order and
  LoRA init; `--epochs` overrides the config.
- `predict.batch_size` in the config generates several messages at once (1 on a CPU, 8–16 on an A100);
  decoding is greedy, so answers do not change.
- `evaluate.py` reports JSON validity, category accuracy and macro-F1, item count, and field
  precision / recall / F1 with a **bootstrap 95% interval** (the real test set has only 85 messages).
- **Real split:** 748 / 76 / 85 messages (train / val / test) after dropping duplicates, grouped by
  sender, so test messages come from unseen senders. Every experiment uses the same `data/splits.csv`.
- **Input:** the message with URLs and blank lines shrunk. **Target:** the labels with null fields removed.
- **Length:** rows longer than `max_seq_len` are skipped in training: ~16–22% at 2048 tokens (laptop
  configs), ~2% at 4096 (IDUN configs). Prediction cuts inputs longer than `predict.max_prompt_tokens`.
- **Laptop tips:** keep it plugged in and turn off sleep. A sleeping laptop pauses the run.
- **Caveat:** the real reference answers come from an LLM, not a human. Scores measure agreement with that LLM.

## Running on IDUN

IDUN is NTNU's GPU cluster. The `idun/` scripts wrap everything; `idun/config.env` is the only file to edit.

| file | what it does |
|---|---|
| `idun/config.env` | your Slurm account, Python module, paths, which models to download |
| `idun/setup.sh` | one-time: virtual environment, packages, model downloads, shows your accounts |
| `idun/env.sh` | environment for every job (modules, venv, offline model cache) |
| `idun/job.slurm` | generic one-GPU job (`GPUQ`, one A100) that runs any command |
| `idun/submit.sh` | `submit.sh [--after ID] <time> <name> <command>` - submit one command |
| `idun/experiment.sh` | train, then predict + evaluate, as two chained jobs |
| `idun/zeroshot.sh` | zero-shot baseline of a model on one dataset |

### 1. First time

1. **Connect.** On campus or through the NTNU VPN: `ssh <user>@idun-login1.hpc.ntnu.no`.
   (VS Code "Remote - SSH" to the same host works well for editing.)
2. **Code.** Put the repository in `/cluster/work/<user>/master` (room, but **no backup**). Either push it
   to a *private* GitHub repo and `git clone` it there, or copy it from the laptop:
   `scp -r scripts configs idun generate_mock_broker_emails.py requirements-*.txt <user>@idun-login1.hpc.ntnu.no:/cluster/work/<user>/master/`.
   `.gitignore` keeps `data/`, `models/` and `output/` out of git.
3. **Data.** The real e-mails never go into git; copy them directly (check that your data agreement allows
   storing them on IDUN):
   `scp data/example_data_llm.tsv <user>@idun-login1.hpc.ntnu.no:/cluster/work/<user>/master/data/`.
   Then on IDUN build both datasets (cheap, no GPU needed):
   ```
   cd /cluster/work/$USER/master
   module load Python/3.11.5-GCCcore-13.2.0          # same module as in config.env
   python generate_mock_broker_emails.py --n 5000 --seed 42
   ```
   and, after step 5, with the venv active: `python scripts/llm/build_sft_data.py && python scripts/llm/build_mock_sft.py`.
4. **Settings.** Edit `idun/config.env`: set `IDUN_ACCOUNT` (list yours with
   `sacctmgr show assoc format=Account%25,User,QOS | grep $USER`) and check `PY_MODULE` against
   `module spider Python`.
5. **Install.** `bash idun/setup.sh` - creates the venv, installs `requirements-gpu.txt`, downloads the
   four Qwen2.5 models (~25 GB) to `/cluster/work/<user>/hf`, and prints your accounts and quota.
6. **Smoke test** (20 minutes, one GPU):
   ```
   bash idun/submit.sh 00:20:00 smoke python scripts/llm/predict.py --config configs/idun-qwen0.5b.yaml --limit 5
   squeue -u $USER                 # wait for it
   cat logs/smoke-*.out            # GPU name, five predictions, run time
   ```

### 2. Running experiments

```
bash idun/zeroshot.sh   configs/idun-qwen7b.yaml real                          # baseline on real test
bash idun/experiment.sh configs/idun-qwen7b.yaml mock q7-mock --epochs 1       # train on mock
bash idun/experiment.sh configs/idun-qwen7b.yaml real q7-real-s1 --seed 1      # train on real
bash idun/experiment.sh configs/idun-qwen7b.yaml real q7-mock2real --init-adapter models/q7-mock
ALSO_EVAL=real bash idun/experiment.sh configs/idun-qwen7b.yaml mock q7-mock   # ... also score on real test
DRY_RUN=1 bash idun/experiment.sh ...                                          # print the sbatch commands only
```

`experiment.sh` submits the training job and a second job that waits for it (`afterok`) and then
predicts and scores val and test (and test_iid for mock). Logs go to `logs/<job>-<id>.out`, scores to
`output/llm/results.csv`. Useful commands: `squeue -u $USER`, `sacct -j <id>`, `scancel <id>`,
`idun-slurm-quota` (hours left). Time limits: `TRAIN_TIME=12:00:00 PREDICT_TIME=06:00:00 bash idun/experiment.sh ...`.

**Time the first job before queueing many.** Look at the training speed in the log
(`it/s`, and `done in N min`) and the `s/message` printed by `evaluate.py`, and extrapolate.

Copy results back to the laptop (they are small; the adapters are a few hundred MB):

```
scp -r <user>@idun-login1.hpc.ntnu.no:/cluster/work/<user>/master/output/llm ./output/
```

### 3. Suggested experiment order

Choose settings (epochs, learning rate, model) on **val** only; run **test** once per final setting.

| | experiment | question it answers |
|---|---|---|
| E1 | zero-shot, Qwen2.5 0.5B / 1.5B / 3B / 7B, on real test and mock test | how far does the instruction alone get, and how does size help? |
| E2 | fine-tune on mock; score mock test **and** test_iid, then real test (`ALSO_EVAL=real`) | does the model read or recall (test_iid − test gap)? how far does synthetic data alone get on real e-mails? |
| E3 | fine-tune on real (748 rows), seeds 1–3 | the real-data reference, with its spread |
| E4 | mock → real: `--init-adapter models/<E2 run>`, real `--max-train` 100 / 300 / 748, with and without mock pre-training | **main result**: does synthetic pre-training reduce how many real labels you need? |
| E5 | ablations: `--boilerplate none` mock data, noise 0 vs 0.25, model size | which parts of the synthetic data matter? |

Reading the scores: look at field F1 *with its interval* - differences inside overlapping intervals on
85 messages are not real differences. `--fields` shows the best and worst fields, `--by category` the
categories; `truncated_inputs` counts messages that were cut.
