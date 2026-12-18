#!/usr/bin/env bash
# Judge every (pair, candidate predicate) of the predicate experiment once with gpt-oss-120b (about 2 h on two H200 GPUs).
# Same settings as the main run: title + abstract, fullest synonym list. Resumable.
# Needs a checker whose prompt shows non-Biolink predicates without prefix (branch pubtator_checker_predicates), and
#   bash scripts/start_vllm.sh gpt-oss-120b-vllm 0 8120  and  bash scripts/start_vllm.sh gpt-oss-120b-vllm 1 8121
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
NAMES_FILE=$PROJECT_ROOT/data/names/curie_names_babel.tsv bash scripts/09_run_judge.sh "$PROJECT_ROOT/data/samples/predicate_arms.parquet" predicates/r01 \
  gpt-oss-120b "8120 8121" 512 --include_title --pmid_cache "$PROJECT_ROOT/data/samples/pmid_cache_pairs.db" \
  --predicate_file "$PROJECT_ROOT/inputs/predicate_definitions.tsv"
