#!/usr/bin/env bash
# Collect every known label for each CURIE in the KG from the Translator Node Normalizer,
# using LLM_PMID_Checker's own (unmodified) script. About 450 requests of 500 CURIEs.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
mkdir -p data/names
python "$CHECKER_DIR"/scripts/extract_curie_names.py \
  --input "$PROJECT_ROOT/data/pairs/pairs.parquet" \
  --output "$PROJECT_ROOT/data/names/curie_all_names.tsv" \
  --batch-size 500 --max-concurrent 5
curl -s https://nodenormalization-sri.renci.org/status > data/names/node_normalizer_status.json
