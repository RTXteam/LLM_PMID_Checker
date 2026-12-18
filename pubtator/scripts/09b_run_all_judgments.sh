#!/usr/bin/env bash
# Run every LLM judgment used in the report (about 3 hours on two H200 GPUs).
# Safe to re-run: finished rows are skipped, so an interrupted run continues.
#
#   run name        rows      model  title shown?  synonyms
#   upstream_120b    7,000    120b   no            Node Normalizer (LLM_PMID_Checker as shipped)
#   title_120b       7,000    120b   yes           Node Normalizer
#   title_syn_20b    7,000    20b    yes           + MeSH / NCBI Gene terms
#   main_120b      122,961    120b   yes           + MeSH / NCBI Gene terms   <- the main result
set -euo pipefail
cd "$(dirname "$0")/.."
S=$PWD/data/samples
BASIC=$PWD/data/names/curie_all_names.tsv
up() { curl -s "http://127.0.0.1:$1/health" >/dev/null; }

up 8120 || bash scripts/start_vllm.sh gpt-oss-120b-vllm 0 8120
(
  NAMES_FILE=$BASIC bash scripts/09_run_judge.sh "$S/compare.parquet" upstream_120b gpt-oss-120b "8120" 512
) &
(
  if ! up 8121; then
    up 8020 || bash scripts/start_vllm.sh gpt-oss-20b-vllm 1 8020
    bash scripts/09_run_judge.sh "$S/compare.parquet" title_syn_20b gpt-oss-20b "8020" 512 --include_title
    bash scripts/stop_vllm.sh 8020; sleep 15
    bash scripts/start_vllm.sh gpt-oss-120b-vllm 1 8121
  fi
  NAMES_FILE=$BASIC bash scripts/09_run_judge.sh "$S/compare.parquet" title_120b gpt-oss-120b "8121" 512 --include_title
) &
wait
bash scripts/09_run_judge.sh "$S/judge_input.parquet" main_120b gpt-oss-120b "8120 8121" 512 --include_title
