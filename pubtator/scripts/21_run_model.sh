#!/usr/bin/env bash
# Run the model comparison for one model with the settings of the gpt-oss vote experiment
# (title + abstract, fullest synonym list). Resumable: finished rows are skipped.
#   bash scripts/21_run_model.sh <model, e.g. qwen3.8-27b> "<port> [port ...]" [concurrency per server]
# The server(s) must be running: scripts/start_vllm.sh <model>-vllm <gpus> <port>
#
#   labeled       219 labeled triples that ship with LLM_PMID_Checker
#   control       2,087 deliberately wrong triples
#   deep/r01..r09 the 7,000 pairs judged by every model (includes the 140 graded pairs), 9 votes
#   wide/r01      the other 60,344 pairs of the main sample, so that deep/r01 + wide/r01 = 67,344 pairs
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
MODEL=$1; PORTS=$2; CONC=${3:-320}
S=$PROJECT_ROOT/data/samples; D=$PROJECT_ROOT/data/judge_check; OUT=models/$MODEL
export NAMES_FILE=$PROJECT_ROOT/data/names/curie_names_babel.tsv
mkdir -p "results/judgments/$OUT" "logs/judgments/$OUT"
{ date '+%F %T'; echo "checker commit: $(git -C "$CHECKER_DIR" rev-parse HEAD)"; echo "uncommitted changes: $(git -C "$CHECKER_DIR" status --porcelain -- main.py src model_profiles | wc -l)"; \
  cat "$CHECKER_DIR/model_profiles/$MODEL-vllm.json"; } >> "results/judgments/$OUT/provenance.txt"
step() { echo "== $1  $(date '+%F %T')"; }
judge() { step "$2"; bash scripts/09_run_judge.sh "$S/$1.parquet" "$OUT/$2" "$MODEL" "$PORTS" "$CONC" --include_title --pmid_cache "$S/pmid_cache_pairs.db"; }
step labeled
VLLM_MODEL_URLS="$MODEL-vllm=http://127.0.0.1:${PORTS%% *}" bash scripts/run_checker.sh --input "$D/labeled.tsv" --output "$PROJECT_ROOT/results/judgments/$OUT/labeled.db" \
  --val_model "$MODEL-vllm" --pmid_cache "$D/pmid_cache.db" --node_dict "$D/nodes.jsonl" --names_file "$D/curie_names_babel.tsv" --max_concurrent 128 --include_title > "logs/judgments/$OUT/labeled.log" 2>&1
judge control control
judge compare deep/r01
judge pairs_rest wide/r01
for i in 02 03 04 05 06 07 08 09; do judge compare "deep/r$i"; done
step "all done"
