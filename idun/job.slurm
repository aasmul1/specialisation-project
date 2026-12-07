#!/bin/bash
# Generic one-GPU job. Submit through idun/submit.sh, which adds the account, time and name:
#   bash idun/submit.sh 04:00:00 my-run python scripts/llm/train_sft.py --config ... --run ...
#SBATCH --partition=GPUQ
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out

set -eo pipefail   # no -u: module scripts read unset variables
source idun/env.sh
echo "job $SLURM_JOB_ID on $(hostname), $(date)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
# memory.used should be ~0 MiB here; if not, another process already holds this GPU
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader || true
echo "+ $*"
start=$(date +%s)
"$@"
echo "done in $(( ($(date +%s) - start) / 60 )) min"
