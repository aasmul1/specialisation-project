#!/bin/bash
# Zero-shot baseline: the untrained model with the full instruction, on one dataset.
#
#   bash idun/zeroshot.sh <config> <data> [split ...]
#   bash idun/zeroshot.sh configs/idun-qwen7b.yaml real              # real test
#   bash idun/zeroshot.sh configs/idun-qwen7b.yaml mock test test_iid
#
# Output: output/llm/zeroshot-<model>[-mock]/ ; DRY_RUN=1 prints the sbatch command.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -lt 2 ]; then sed -n '2,8p' "$0"; exit 1; fi
config=$1; data=$2; shift 2
splits=${*:-test}

model=$(python3 -c "import sys, re; print(re.search(r'^model:\s*(\S+)', open(sys.argv[1]).read(), re.M).group(1).split('/')[-1])" "$config")
run="zeroshot-$model"; [ "$data" = real ] || run+="-$data"

cmd=""
for s in $splits; do
    cmd+="python scripts/llm/predict.py --config $config --data $data --split $s && "
    cmd+="python scripts/llm/evaluate.py $run --split $s && "
done
cmd+="echo done"
id=$(bash idun/submit.sh "${PREDICT_TIME:-04:00:00}" "$run" bash -c "$cmd")
echo "submitted $id ($run)"
