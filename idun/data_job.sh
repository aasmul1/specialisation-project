#!/bin/bash
# Interactive CPU job for the real-data scripts (profile_raw.py, inspect_raw.py, sample_raw.py),
# with modules and the virtual environment loaded. Run it on a login node, inside tmux:
#
#   bash idun/data_job.sh [time] [cpus] [memory]      default: 02:00:00 8 64G
#
# The job ends when you type exit or the time runs out. See idun/REAL_DATA.md.
set -eo pipefail
cd "$(dirname "$0")/.."
source idun/config.env
time_limit=${1:-02:00:00}; cpus=${2:-8}; mem=${3:-64G}
exec srun --account="$IDUN_ACCOUNT" --partition=CPUQ --cpus-per-task="$cpus" --mem="$mem" \
    --time="$time_limit" --job-name=realdata --pty \
    bash -c "cd '$PWD' && source idun/env.sh && echo \"job \$SLURM_JOB_ID on \$(hostname), python: \$(which python)\" && exec bash -i"
