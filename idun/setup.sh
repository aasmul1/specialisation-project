#!/bin/bash
# One-time setup on an IDUN login node:  bash idun/setup.sh
#   1. loads Python, creates the virtual environment in $VENV and installs the packages
#   2. downloads the models in $MODELS to $HF_HOME (jobs then run offline)
#   3. shows your Slurm accounts and quota
# Safe to re-run: existing packages and models are reused.
set -eo pipefail   # no -u: module scripts read unset variables
cd "$(dirname "$0")/.."
source idun/config.env

module purge
if ! module load "$PY_MODULE" 2>/dev/null; then
    echo "Cannot load module '$PY_MODULE'. Pick one from 'module spider Python' and set PY_MODULE in idun/config.env."
    exit 1
fi
python --version

if [ ! -d "$VENV" ]; then
    mkdir -p "$(dirname "$VENV")"
    python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip
pip install -r requirements-gpu.txt
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| transformers', transformers.__version__, '| peft', peft.__version__)"

mkdir -p "$HF_HOME"
for m in $MODELS; do
    echo "downloading $m"
    python -c "from huggingface_hub import snapshot_download; snapshot_download('$m', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', 'tokenizer*'])"
done
du -sh "$HF_HOME"

echo
echo "Your Slurm accounts (put one in IDUN_ACCOUNT in idun/config.env):"
sacctmgr show assoc format=Account%25,User,QOS | grep -e QOS -e "$USER" || true
idun-slurm-quota 2>/dev/null || true
[ -n "$IDUN_ACCOUNT" ] || echo "!! IDUN_ACCOUNT is still empty in idun/config.env"
echo "Setup done. Next: bash idun/submit.sh 00:20:00 smoke python scripts/llm/predict.py --config configs/idun-qwen0.5b.yaml --limit 5"
