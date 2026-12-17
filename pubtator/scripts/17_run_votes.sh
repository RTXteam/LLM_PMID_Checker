#!/usr/bin/env bash
# Judge the same pairs many times, to see how much verdicts vary by chance and whether a majority
# vote gives different results from a single pass. About 15 hours on two H200 GPUs.
#
#   votes/deep/r01..r30       7,000 pairs ("compare", 1,000 per predicate, includes the human-graded 140), 30 times
#   votes/tagged/r01..r09     the same 7,000 pairs, plus the exact words PubTator tagged in each abstract
#   votes/wide/r01..r09       the other 60,344 pairs of the "pairs" sample, 9 times
#
# deep (first 9 repeats) + wide = 9 votes for each of the 67,344 pairs behind the report's main table.
# All use title + abstract and the fullest synonym list (Node Normalizer + MeSH + NCBI Gene + Babel, at most
# 100 names per node; results/tables/synonym_limit.csv shows that longer lists add nothing).
# Temperature is 0.1 (checker default) and requests carry no seed, so repeats are independent draws.
# Repeats run one after the other: stopping early leaves complete repeats, re-running continues.
# Needs: start_vllm.sh gpt-oss-120b-vllm 0 8120  and  start_vllm.sh gpt-oss-120b-vllm 1 8121
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
S=$PROJECT_ROOT/data/samples
CACHE=$S/pmid_cache_pairs.db
export NAMES_FILE=$PROJECT_ROOT/data/names/curie_names_babel.tsv
python - "$CACHE" <<'PY'
import os, sqlite3, sys
import duckdb
S = "data/samples"
duckdb.sql(f"""COPY (SELECT subject_curie, predicate, object_curie, PMID, edge_id FROM '{S}/pairs.parquet'
               ANTI JOIN '{S}/compare.parquet' USING (edge_id, PMID)) TO '{S}/pairs_rest.parquet' (FORMAT parquet)""")
if not os.path.exists(sys.argv[1]):      # a small cache with only the needed abstracts, so each repeat starts in seconds
    src, tmp = sqlite3.connect("file:data/abstracts/pmid_cache.db?mode=ro", uri=True), sys.argv[1] + ".tmp"
    dst = sqlite3.connect(tmp)
    dst.execute("CREATE TABLE pmid_abstracts (pmid TEXT PRIMARY KEY, title TEXT NOT NULL, abstract TEXT NOT NULL, fetch_date TEXT NOT NULL, error TEXT)")
    dst.execute("CREATE INDEX idx_fetch_date ON pmid_abstracts(fetch_date)")
    for p in duckdb.sql(f"SELECT DISTINCT substr(PMID, 6) FROM '{S}/pairs.parquet'").fetchall():
        dst.execute("INSERT INTO pmid_abstracts VALUES (?,?,?,?,?)",
                    src.execute("SELECT pmid, title, abstract, fetch_date, error FROM pmid_abstracts WHERE pmid = ?", p).fetchone())
    dst.commit(); dst.close(); os.rename(tmp, sys.argv[1])
PY
repeat() {   # name, input, number of repeats
  for i in $(seq -f %02g 1 "$3"); do
    echo "== $1 $i  $(date '+%F %T')"
    bash scripts/09_run_judge.sh "$S/$2.parquet" "votes/$1/r$i" gpt-oss-120b "8120 8121" 512 --include_title --pmid_cache "$CACHE"
  done
}
repeat deep   compare          30
repeat tagged compare_mentions  9
repeat wide   pairs_rest        9
echo "all done  $(date '+%F %T')"
