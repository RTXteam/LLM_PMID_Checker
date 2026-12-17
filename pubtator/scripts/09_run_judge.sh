#!/usr/bin/env bash
# Judge an input parquet with LLM_PMID_Checker, splitting the rows over one or more servers.
#   bash scripts/09_run_judge.sh <input.parquet> <run_name> <model> "<port> [port ...]" [concurrency per server] [extra main.py flags]
# NAMES_FILE overrides the synonym file (default: data/names/curie_names_enriched.tsv).
# Output: results/judgments/<run_name>/shard<k>.db. Re-running the same command resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
INPUT=$1; RUN=$2; MODEL=$3; read -ra PORTS <<< "$4"; CONC=${5:-512}; shift $(( $# < 5 ? $# : 5 ))
OUT=$PROJECT_ROOT/results/judgments/$RUN; LOGS=$PROJECT_ROOT/logs/judgments/$RUN
mkdir -p "$OUT" "$LOGS"
N=${#PORTS[@]}
python - "$INPUT" "$OUT" "$N" <<'PY'
import sys, duckdb
src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
for k in range(n):
    duckdb.sql(f"COPY (SELECT * FROM '{src}' WHERE hash(edge_id || PMID) % {n} = {k} ORDER BY md5(edge_id || PMID)) "
               f"TO '{out}/shard{k}.input.parquet' (FORMAT parquet)")
PY
pids=()
for k in "${!PORTS[@]}"; do
  VLLM_MODEL_URLS="$MODEL-vllm=http://127.0.0.1:${PORTS[$k]}" bash scripts/run_checker.sh \
    --input "$OUT/shard$k.input.parquet" --output "$OUT/shard$k.db" --val_model "$MODEL-vllm" \
    --pmid_cache "$PROJECT_ROOT/data/abstracts/pmid_cache.db" \
    --node_dict "$PROJECT_ROOT/data/nodes.jsonl" \
    --names_file "${NAMES_FILE:-$PROJECT_ROOT/data/names/curie_names_enriched.tsv}" \
    --max_concurrent "$CONC" "$@" >> "$LOGS/shard$k.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
grep -ahE "^Newly evaluated|^  (yes|maybe|no|error):" "$LOGS"/shard*.log || true
exit $rc
