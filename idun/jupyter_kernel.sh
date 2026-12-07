#!/bin/bash
# Jupyter kernel for this project (registered by idun/setup_kernel.sh): modules + venv from env.sh.
source "$(dirname "$0")/env.sh" >/dev/null 2>&1
exec python -m ipykernel_launcher "$@"
