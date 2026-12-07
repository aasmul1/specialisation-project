#!/bin/bash
# One experiment = train, then predict + evaluate, as two chained GPU jobs.
#
#   bash idun/experiment.sh <config> <data> <run> [extra train_sft.py args]
#
#   bash idun/experiment.sh configs/idun-qwen7b.yaml mock q7-mock --epochs 1
#   bash idun/experiment.sh configs/idun-qwen7b.yaml real q7-real-s1 --seed 1
#   bash idun/experiment.sh configs/idun-qwen7b.yaml real q7-mock2real --init-adapter models/q7-mock
#   bash idun/experiment.sh configs/idun-qwen7b.yaml real q7-real-n100 --max-train 100
#
# The second job predicts val and test (and test_iid for mock) and evaluates them.
# ALSO_EVAL=real  additionally scores the adapter on that dataset's test set
#                 (e.g. a mock-trained model on real test).
# TRAIN_TIME / PREDICT_TIME  job time limits (default 08:00:00 / 04:00:00).
# DRY_RUN=1       print the sbatch commands instead of submitting.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -lt 3 ]; then sed -n '2,17p' "$0"; exit 1; fi
config=$1; data=$2; run=$3; shift 3

train_id=$(bash idun/submit.sh "${TRAIN_TIME:-08:00:00}" "train-$run" \
    python scripts/llm/train_sft.py --config "$config" --data "$data" --run "$run" "$@")

splits="val test"
[ "$data" = mock ] && splits="val test test_iid"
eval_cmd=""
for s in $splits; do
    eval_cmd+="python scripts/llm/predict.py --adapter models/$run --split $s && "
    eval_cmd+="python scripts/llm/evaluate.py $run --split $s && "
done
if [ -n "${ALSO_EVAL:-}" ]; then
    eval_cmd+="python scripts/llm/predict.py --adapter models/$run --data $ALSO_EVAL && "
    eval_cmd+="python scripts/llm/evaluate.py $run-on-$ALSO_EVAL && "
fi
eval_cmd+="echo all predictions done"

pred_id=$(bash idun/submit.sh --after "$train_id" "${PREDICT_TIME:-04:00:00}" "predict-$run" bash -c "$eval_cmd")
echo "submitted: train $train_id -> predict/evaluate $pred_id   (squeue -u \$USER; logs/ for output)"
