#!/usr/bin/env bash
# Build the project-local conda env in ./env (nothing is installed elsewhere).
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
conda env create -y -p "$PROJECT_ROOT/env" -f environment.yml
REQ=requirements.txt
[ -f requirements.lock.txt ] && REQ=requirements.lock.txt
"$PROJECT_ROOT/env/bin/python" -m pip install -r "$REQ"
vllm download-kernels   # precompiled GPU kernels, from PyPI/NVIDIA
[ -f requirements.lock.txt ] || "$PROJECT_ROOT/env/bin/python" -m pip freeze > requirements.lock.txt
