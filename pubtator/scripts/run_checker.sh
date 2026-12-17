#!/usr/bin/env bash
# Run LLM_PMID_Checker's main.py from anywhere; all arguments are passed through.
# Model -> server address mapping (see start_vllm.sh); override with VLLM_MODEL_URLS.
set -euo pipefail
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
source "$PROJECT/env.sh"
export VLLM_MODEL_URLS="${VLLM_MODEL_URLS:-gpt-oss-120b-vllm=http://127.0.0.1:8120,gpt-oss-20b-vllm=http://127.0.0.1:8020}"
cd "$CHECKER_DIR"
exec python main.py --predicate_file data/biolink_data/biolink_predicates.tsv "$@"
