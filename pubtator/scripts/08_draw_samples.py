"""Draw the two stratified random samples that the LLM judges.

Sample "pairs": for each predicate, N_PAIRS random (edge, PMID) pairs among those whose
                PMID has an abstract. Answers: how often does a cited abstract support the edge?
Sample "edges": for each predicate, N_EDGES random edges among those with at least one
                abstract; every PMID with an abstract is judged, up to MAX_PMIDS chosen at
                random. Answers: how many edges have at least one supporting abstract?

Sampling order is the MD5 of (seed, id), so it is reproducible on any machine and a larger N
always contains the smaller sample.

Output: data/samples/{pairs,edges}.parquet  (membership)
        data/samples/judge_input.parquet    (union of both, one row per pair: input to the LLM)
        data/samples/compare.parquet        (N_COMPARE pairs per predicate from "pairs", re-judged
                                             without the title and with the 20b model)
"""
import os

import duckdb

SEED = "pubtator-v1"
N_PAIRS, N_EDGES, MAX_PMIDS, N_COMPARE = 10_000, 4_000, 25, 1_000

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/data/samples"
os.makedirs(OUT, exist_ok=True)
con = duckdb.connect()
con.execute("SET threads=64; SET memory_limit='300GB'")
con.execute(f"SET temp_directory='{ROOT}/.cache/tmp/duckdb'")
con.execute(f"CREATE VIEW p AS SELECT * FROM '{ROOT}/data/pairs/pairs.parquet' WHERE has_abstract")
key = "subject_curie || '|' || predicate || '|' || object_curie"   # edge ids are random UUIDs

con.execute(f"""COPY (SELECT * FROM p QUALIFY row_number() OVER
    (PARTITION BY predicate ORDER BY md5('{SEED}|pairs|' || {key} || '|' || PMID)) <= {N_PAIRS})
    TO '{OUT}/pairs.parquet' (FORMAT parquet)""")
con.execute(f"""COPY (
    WITH e AS (SELECT predicate, edge_id, any_value({key}) AS k, count(*) AS n_abstracts FROM p GROUP BY ALL),
    chosen AS (SELECT edge_id, n_abstracts FROM e QUALIFY row_number() OVER
               (PARTITION BY predicate ORDER BY md5('{SEED}|edges|' || k)) <= {N_EDGES})
    SELECT p.*, n_abstracts FROM p JOIN chosen USING (edge_id) QUALIFY row_number() OVER
        (PARTITION BY edge_id ORDER BY md5('{SEED}|pmids|' || {key} || '|' || PMID)) <= {MAX_PMIDS})
    TO '{OUT}/edges.parquet' (FORMAT parquet)""")
con.execute(f"""COPY (SELECT DISTINCT subject_curie, predicate, object_curie, PMID, edge_id FROM
    (SELECT subject_curie, predicate, object_curie, PMID, edge_id FROM '{OUT}/pairs.parquet' UNION ALL
     SELECT subject_curie, predicate, object_curie, PMID, edge_id FROM '{OUT}/edges.parquet')
    ORDER BY md5(edge_id || PMID)) TO '{OUT}/judge_input.parquet' (FORMAT parquet)""")
con.execute(f"""COPY (SELECT subject_curie, predicate, object_curie, PMID, edge_id FROM '{OUT}/pairs.parquet'
    QUALIFY row_number() OVER (PARTITION BY predicate ORDER BY md5('{SEED}|pairs|' || {key} || '|' || PMID)) <= {N_COMPARE})
    TO '{OUT}/compare.parquet' (FORMAT parquet)""")
print(con.execute(f"""SELECT predicate, count(*) AS pairs_sample,
    (SELECT count(DISTINCT edge_id) FROM '{OUT}/edges.parquet' x WHERE x.predicate = a.predicate) AS edges_sample,
    (SELECT count(*) FROM '{OUT}/edges.parquet' x WHERE x.predicate = a.predicate) AS edges_sample_rows,
    (SELECT count(DISTINCT edge_id) FROM '{OUT}/edges.parquet' x WHERE x.predicate = a.predicate AND n_abstracts > {MAX_PMIDS}) AS edges_capped
    FROM '{OUT}/pairs.parquet' a GROUP BY 1 ORDER BY 1""").df().to_string())
print("rows to judge:", con.execute(f"SELECT count(*) FROM '{OUT}/judge_input.parquet'").fetchone()[0])
