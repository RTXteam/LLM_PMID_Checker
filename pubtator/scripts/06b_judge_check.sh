#!/usr/bin/env bash
# Score both models on the 221 human-labeled triples, with and without the title.
# Needs servers: start_vllm.sh gpt-oss-120b-vllm 0 8120  and  start_vllm.sh gpt-oss-20b-vllm 1 8020
set -euo pipefail
cd "$(dirname "$0")/.."
D=$PWD/data/judge_check; mkdir -p results/judge_check logs/judge_check
for m in 120b 20b; do
  for t in abstract title_abstract; do
    flag=(); [ $t = title_abstract ] && flag=(--include_title)
    bash scripts/run_checker.sh --input "$D/labeled.tsv" --output "$PWD/results/judge_check/${m}_${t}.db" \
      --val_model "gpt-oss-$m-vllm" --pmid_cache "$D/pmid_cache.db" --node_dict "$D/nodes.jsonl" \
      --names_file "$D/curie_all_names.tsv" --max_concurrent 64 --overwrite "${flag[@]}" \
      > "logs/judge_check/${m}_${t}.log" 2>&1 &
  done
done
wait
