"""Flatten the KGX edges to one row per (edge, PMID) and summarize the population.

LLM_PMID_Checker judges one (subject, predicate, object, PMID) at a time, so an edge
with 5 publications becomes 5 rows.

Output: data/pairs/pairs.parquet       all (edge, PMID) rows, with has_abstract / has_title
        results/population.csv         counts per predicate (quoted in the report)
"""
import os

import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(f"{ROOT}/data/pairs", exist_ok=True)
con = duckdb.connect()
con.execute("SET threads=64; SET memory_limit='300GB'")
con.execute(f"SET temp_directory='{ROOT}/.cache/tmp/duckdb'")
con.execute(f"""COPY (
    WITH edges AS (
        SELECT id AS edge_id, subject AS subject_curie, predicate, object AS object_curie,
               original_subject, original_object, len(publications) AS n_pmids, publications
        FROM read_json('{ROOT}/data/edges.jsonl', format='newline_delimited', columns={{
            id:'VARCHAR', subject:'VARCHAR', predicate:'VARCHAR', object:'VARCHAR',
            original_subject:'VARCHAR', original_object:'VARCHAR', publications:'VARCHAR[]'}})),
    pairs AS (SELECT * EXCLUDE (publications), unnest(publications) AS PMID FROM edges)
    SELECT p.*, NOT a.deleted AND NOT a.not_in_pubmed_files AND a.abstract != '' AS has_abstract,
           NOT a.deleted AND NOT a.not_in_pubmed_files AND a.title != '' AS has_title
    FROM pairs p JOIN read_parquet('{ROOT}/data/abstracts/abstracts.parquet') a
      ON substr(p.PMID, 6)::BIGINT = a.pmid
    ORDER BY edge_id, PMID) TO '{ROOT}/data/pairs/pairs.parquet' (FORMAT parquet, COMPRESSION zstd)""")
df = con.execute(f"""
    WITH e AS (SELECT predicate, edge_id, count(*) AS n, count(*) FILTER (has_abstract) AS n_abs,
                      count(*) FILTER (has_title AND NOT has_abstract) AS n_title_only
               FROM '{ROOT}/data/pairs/pairs.parquet' GROUP BY ALL)
    SELECT coalesce(predicate, 'ALL') AS predicate, count(*) AS edges, sum(n)::BIGINT AS pairs,
           sum(n_abs)::BIGINT AS pairs_with_abstract, sum(n_title_only)::BIGINT AS pairs_title_only,
           count(*) FILTER (n_abs > 0) AS edges_with_abstract,
           count(*) FILTER (n = 1) AS edges_with_one_pmid,
           median(n) AS median_pmids_per_edge, max(n) AS max_pmids_per_edge
    FROM e GROUP BY ROLLUP (predicate) ORDER BY edges DESC""").df()
df.to_csv(f"{ROOT}/results/population.csv", index=False)
print(df.to_string())
