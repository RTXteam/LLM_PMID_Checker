#!/usr/bin/env bash
# Download the two LLMs that LLM_PMID_Checker supports into ./models
# (weights + tokenizer only; the duplicate "original/" and "metal/" copies are skipped).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
source env.sh
for m in gpt-oss-120b gpt-oss-20b; do
  hf download "openai/$m" --local-dir "models/$m" --exclude "original/*" --exclude "metal/*"
done
# Record the exact upstream revision of what was downloaded.
python - <<'PY'
import glob, json
rev = {}
for p in glob.glob("models/*/.cache/huggingface/download/config.json.metadata"):
    rev[p.split("/")[1]] = open(p).readline().strip()
json.dump(rev, open("results/model_revisions.json", "w"), indent=2, sort_keys=True)
print(rev)
PY
