# Environment for every job (sourced by job.slurm): modules, venv, offline model cache.
# Jobs run in the folder they were submitted from (the repository root, via submit.sh).
source "$(dirname "${BASH_SOURCE[0]}")/config.env"
type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1 || true
module purge
module load "$PY_MODULE"
source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1            # models come from $HF_HOME, downloaded by setup.sh
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1          # progress shows up in the log as it happens
