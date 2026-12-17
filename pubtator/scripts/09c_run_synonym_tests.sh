#!/usr/bin/env bash
# Synonym-list experiments (about 45 minutes; needs the two 120b servers on ports 8120 and 8121).
#   repeat_120b                   same input as the main run again: how often do verdicts change by themselves?
#   babel_120b                    same 7,000 pairs, main-run list + Babel synonyms
#   babel_only_120b               same 7,000 pairs, Node Normalizer + Babel (without the MeSH / Gene files)
#   pubtator_defs_120b            main-run input, but each predicate is defined by PubTator's own relation definition
#                                 (inputs/pubtator_relation_definitions.tsv, text from the PubTator 3 tutorial as quoted
#                                 in the Translator ingest's mappings.py) instead of the Biolink definition
#   control_{basic,enriched,babel}  deliberately wrong triples with each list: false "yes" rate
#   mentions_120b                 same 7,000 pairs, main-run list + the exact words PubTator tagged in that abstract
#   judge_check/120b_title_abstract_babel   human-labeled triples with Babel synonyms
set -euo pipefail
cd "$(dirname "$0")/.."
S=$PWD/data/samples; N=$PWD/data/names; D=$PWD/data/judge_check
run() { NAMES_FILE=$N/$3 bash scripts/09_run_judge.sh "$S/$1.parquet" "$2" gpt-oss-120b "8120 8121" 512 --include_title; }
run compare babel_120b       curie_names_babel.tsv
run compare babel_only_120b  curie_names_babel_only.tsv
run compare repeat_120b      curie_names_enriched.tsv
run compare_mentions mentions_120b curie_names_enriched.tsv
run control control_basic    curie_all_names.tsv
run control control_enriched curie_names_enriched.tsv
run control control_babel    curie_names_babel.tsv
bash scripts/run_checker.sh --input "$D/labeled.tsv" --output "$PWD/results/judge_check/120b_title_abstract_babel.db" \
  --val_model gpt-oss-120b-vllm --pmid_cache "$D/pmid_cache.db" --node_dict "$D/nodes.jsonl" \
  --names_file "$D/curie_names_babel.tsv" --max_concurrent 64 --overwrite --include_title > logs/judge_check/120b_title_abstract_babel.log 2>&1
NAMES_FILE=$N/curie_names_enriched.tsv bash scripts/09_run_judge.sh "$S/compare.parquet" pubtator_defs_120b gpt-oss-120b "8120 8121" 512 \
  --include_title --predicate_file "$PWD/inputs/pubtator_relation_definitions.tsv"
