"""Build the extra inputs used to test the synonym lists and to cross-check the judge.

Output: data/samples/control.parquet           deliberately wrong triples: 300 pairs per predicate from
            "compare" with the object replaced by the object of another random pair of the same
            predicate. Triples whose new entity pair is in the KG with the same PMID are dropped.
            A good judge should almost never answer "yes" here.
        data/samples/blind_items.parquet       140 pairs from "compare" for blind human grading, in 20
                                               blocks of 7 with one pair per predicate, so that grading
                                               only the first blocks still gives a balanced sample
"""
import os

import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = f"{ROOT}/data/samples"
con = duckdb.connect()
con.execute("SET threads=32")
con.execute(f"""CREATE TABLE c AS SELECT *, row_number() OVER (PARTITION BY predicate
    ORDER BY md5('control|' || subject_curie || object_curie || PMID)) AS r FROM '{S}/compare.parquet'""")
con.execute(f"""CREATE TABLE control AS
    SELECT a.subject_curie, a.predicate, b.object_curie, a.PMID, a.edge_id, a.object_curie AS true_object
    FROM c a JOIN c b ON a.predicate = b.predicate AND b.r = a.r + 300
    WHERE a.r <= 300 AND b.object_curie NOT IN (a.object_curie, a.subject_curie)""")
con.execute(f"""COPY (SELECT * FROM control x WHERE NOT EXISTS (SELECT 1 FROM '{ROOT}/data/pairs/pairs.parquet' p
    WHERE p.PMID = x.PMID AND least(p.subject_curie, p.object_curie) = least(x.subject_curie, x.object_curie)
    AND greatest(p.subject_curie, p.object_curie) = greatest(x.subject_curie, x.object_curie)))
    TO '{S}/control.parquet' (FORMAT parquet)""")
print("control rows:", con.execute(f"SELECT count(*) FROM '{S}/control.parquet'").fetchone()[0])

con.execute(f"""COPY (WITH x AS (
        SELECT * EXCLUDE r, row_number() OVER (PARTITION BY predicate
            ORDER BY md5('blind|' || subject_curie || object_curie || PMID)) AS block FROM c)
    SELECT row_number() OVER (ORDER BY block, md5('blind-order|' || edge_id || PMID)) AS item, *
    FROM x WHERE block <= 20 ORDER BY item) TO '{S}/blind_items.parquet' (FORMAT parquet)""")
print("blind items:", con.execute(f"SELECT count(*), count(DISTINCT block), max(item) FROM '{S}/blind_items.parquet'").fetchone())
