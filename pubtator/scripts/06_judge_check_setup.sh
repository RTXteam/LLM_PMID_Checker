#!/usr/bin/env bash
# Prepare LLM_PMID_Checker's own 221 labeled triples (data/test_data_biolink.tsv) so the
# LLM judge can be scored against human labels before it is used on PubTator.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
D=$PROJECT_ROOT/data/judge_check; mkdir -p "$D"
cp "$CHECKER_DIR"/data/test_data_biolink.tsv "$D/labeled.tsv"
# Abstracts via E-utilities (two requests); the key is read from NCBI_key.txt, never printed.
export NCBI_API_KEY="$(tr -d '[:space:]' < NCBI_key.txt)"
cd "$CHECKER_DIR"
# (The repo's prefetch script insists on a contact e-mail; its extractor class does not.)
PMID_CACHE_DB=$D/pmid_cache.db PYTHONPATH=. python - "$D/labeled.tsv" <<'PY'
import csv, os, sys, time
from src.pmid_extractor import PMIDExtractor
pmids = sorted({r["PMID"] for r in csv.DictReader(open(sys.argv[1]), delimiter="\t")})
fetcher = PMIDExtractor(api_key=os.environ["NCBI_API_KEY"], email=None)
for i in range(0, len(pmids), 100):
    got = fetcher.extract_abstracts(pmids[i:i + 100])
    print(i, sum(1 for a in got.values() if a.abstract), "abstracts")
    time.sleep(1)
PY
python scripts/extract_curie_names.py --input "$D/labeled.tsv" --output "$D/curie_all_names.tsv"
# main.py only merges synonyms into nodes it already knows, so give it a minimal node file.
python - "$D" <<'PY'
import csv, json, sys
d = sys.argv[1]
names = {}
for r in csv.DictReader(open(f"{d}/labeled.tsv"), delimiter="\t"):
    names[r["subject_curie"]] = r["subject"]; names[r["object_curie"]] = r["object"]
syn = {r["curie_id"]: r["all_names"] for r in csv.DictReader(open(f"{d}/curie_all_names.tsv"), delimiter="\t")}
with open(f"{d}/nodes.jsonl", "w") as f:
    for c, n in names.items():
        f.write(json.dumps({"id": c, "name": n, "category": ""}) + "\n")
with open(f"{d}/curie_all_names.tsv", "w", newline="") as f:   # keep the given name first
    w = csv.writer(f, delimiter="\t"); w.writerow(["curie_id", "all_names"])
    for c, n in names.items():
        extra = [s for s in syn.get(c, "").split("|") if s and s.lower() != n.lower()]
        w.writerow([c, "|".join([n] + extra)])
PY
