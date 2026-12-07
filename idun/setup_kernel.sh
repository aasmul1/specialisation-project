#!/bin/bash
# One-time: register the project's environment as the Jupyter kernel "Python (master)", for
# Jupyter in Open OnDemand and for VS Code over Remote-SSH. Run it on a login node (needs internet):
#   bash idun/setup_kernel.sh
# The kernel starts through idun/jupyter_kernel.sh, so modules and the venv load as in a job.
set -eo pipefail   # no -u: module scripts read unset variables
cd "$(dirname "$0")/.."
source idun/env.sh
pip install -q -r requirements-llm.txt ipykernel
python -m ipykernel install --user --name master --display-name "Python (master)"
kdir="$HOME/.local/share/jupyter/kernels/master"
python - "$kdir/kernel.json" "$PWD/idun/jupyter_kernel.sh" <<'EOF'
import json, sys
path, wrapper = sys.argv[1:]
spec = json.load(open(path))
spec["argv"] = ["bash", wrapper, "-f", "{connection_file}"]
json.dump(spec, open(path, "w"), indent=1)
EOF
echo "kernel 'Python (master)' registered in $kdir"
