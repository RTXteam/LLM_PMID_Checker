# Source this before running anything:  source env.sh
# It activates the project-local conda env and keeps every cache, temp file and
# dotfile inside the project folder (nothing is written to $HOME or /tmp).
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT
export HOME="$PROJECT_ROOT/.cache/home"
export TMPDIR="$PROJECT_ROOT/.cache/tmp"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache/xdg"
export XDG_CONFIG_HOME="$PROJECT_ROOT/.cache/xdg_config"
export CONDA_PKGS_DIRS="$PROJECT_ROOT/.cache/conda_pkgs"
export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export HF_HOME="$PROJECT_ROOT/.cache/hf"
export VLLM_CACHE_ROOT="$PROJECT_ROOT/.cache/vllm"
export VLLM_CONFIG_ROOT="$PROJECT_ROOT/.cache/vllm_config"
export VLLM_NO_USAGE_STATS=1
export TIKTOKEN_RS_CACHE_DIR="$PROJECT_ROOT/.cache/tiktoken"
export PYTHONNOUSERSITE=1
# Shared 768-thread host: one BLAS/OpenMP thread per process unless overridden.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export NUMPY_MADVISE_HUGEPAGE=0
# The LLM_PMID_Checker checkout to use (default: the one this folder is part of, or a clone inside it).
if [ -z "${CHECKER_DIR:-}" ]; then
  if [ -f "$PROJECT_ROOT/../main.py" ]; then CHECKER_DIR="$(cd "$PROJECT_ROOT/.." && pwd)"; else CHECKER_DIR="$PROJECT_ROOT/LLM_PMID_Checker"; fi
fi
export CHECKER_DIR
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$CONDA_PKGS_DIRS" \
         "$PIP_CACHE_DIR" "$HF_HOME" "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT" "$TIKTOKEN_RS_CACHE_DIR"
export PATH="$PROJECT_ROOT/env/bin:$PATH"
