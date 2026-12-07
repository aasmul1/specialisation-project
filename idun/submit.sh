#!/bin/bash
# Submit one command as a GPU job and print its job id.
#
#   bash idun/submit.sh [--after JOBID] <time> <name> <command ...>
#   bash idun/submit.sh 00:20:00 smoke python scripts/llm/predict.py --config configs/idun-qwen0.5b.yaml --limit 5
#
# --after JOBID  start only when that job has finished successfully
# DRY_RUN=1      print the sbatch command instead of submitting
# Logs: logs/<name>-<jobid>.out
set -euo pipefail
cd "$(dirname "$0")/.."
source idun/config.env

dep=()
if [ "${1:-}" = "--after" ]; then
    dep=(--dependency="afterok:$2"); shift 2
fi
if [ $# -lt 3 ]; then
    sed -n '2,10p' "$0"; exit 1
fi
time_limit=$1; name=$2; shift 2
if [ -z "$IDUN_ACCOUNT" ] && [ -z "${DRY_RUN:-}" ]; then
    echo "Set IDUN_ACCOUNT in idun/config.env first."; exit 1
fi

mail=()
if [ -n "${NOTIFY_EMAIL:-}" ]; then
    mail=(--mail-user="$NOTIFY_EMAIL" --mail-type="${NOTIFY_ON:-END,FAIL}")
fi

mkdir -p logs
cmd=(sbatch --parsable --account="${IDUN_ACCOUNT:-ACCOUNT}" --time="$time_limit" --job-name="$name"
     --constraint="$GPU_CONSTRAINT" "${dep[@]}" "${mail[@]}" idun/job.slurm "$@")
if [ -n "${DRY_RUN:-}" ]; then
    echo "${cmd[*]}" >&2
    echo "DRYRUN_$name"
else
    "${cmd[@]}"
fi
