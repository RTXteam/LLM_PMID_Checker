"""Recover the PubTator relation type behind every (edge, PMID) pair of the KGX.

The ingest maps PubTator's relation types to Biolink predicates and does not keep the type: inhibit and
negative_correlate both become negatively_correlated_with, stimulate and positive_correlate both become
positively_correlated_with. This joins the KGX pairs with PubTator's relation file on PMID, original subject,
original object and the predicate the relation type maps to (translator-ingests, pubtator/mappings.py).

Input : data/pairs/pairs.parquet, data/pubtator_relations/relation2pubtator3.gz (release of 2026-11; the KGX used 2026-03)
Output: data/pairs/pair_relations.parquet       one row per (edge, PMID) and matching relation type
        results/tables/relation_types.csv        pairs per relation type in the whole KGX, and how many could be matched
"""
import os

import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAPPING = {"associate": "related_to", "cause": "causes", "drug_interact": "pharmacologically_interacts_with", "inhibit": "negatively_correlated_with",
           "interact": "physically_interacts_with", "negative_correlate": "negatively_correlated_with", "positive_correlate": "positively_correlated_with",
           "prevent": "negatively_correlated_with", "stimulate": "positively_correlated_with", "treat": "treats_or_applied_or_studied_to_treat"}
con = duckdb.connect()
con.execute("SET threads=64; SET memory_limit='300GB'")
con.execute(f"SET temp_directory='{ROOT}/.cache/tmp/duckdb'")
con.execute("CREATE TABLE mapping (relation VARCHAR, predicate VARCHAR)")
con.executemany("INSERT INTO mapping VALUES (?, 'biolink:' || ?)", list(MAPPING.items()))
con.execute(f"""CREATE TABLE rel AS
    SELECT DISTINCT 'PMID:' || column0 AS PMID, column1 AS relation,
           CASE WHEN split_part(column2, '|', 1) = 'Gene' THEN 'NCBIGene:' ELSE '' END || split_part(column2, '|', 2) AS e1,
           CASE WHEN split_part(column3, '|', 1) = 'Gene' THEN 'NCBIGene:' ELSE '' END || split_part(column3, '|', 2) AS e2
    FROM read_csv('{ROOT}/data/pubtator_relations/relation2pubtator3.gz', delim='\\t', header=false, quote='', escape='', all_varchar=true)""")
con.execute(f"""COPY (SELECT p.edge_id, p.PMID, r.relation FROM '{ROOT}/data/pairs/pairs.parquet' p
    JOIN rel r ON r.PMID = p.PMID AND r.e1 = p.original_subject AND r.e2 = p.original_object
    JOIN mapping m ON m.relation = r.relation AND m.predicate = p.predicate)
    TO '{ROOT}/data/pairs/pair_relations.parquet' (FORMAT parquet)""")
t = con.execute(f"""WITH r AS (SELECT edge_id, PMID, string_agg(relation, '+' ORDER BY relation) AS relation FROM '{ROOT}/data/pairs/pair_relations.parquet' GROUP BY ALL)
    SELECT p.predicate, coalesce(r.relation, '(no match)') AS relation, count(*) AS pairs, count(*) FILTER (p.has_abstract) AS pairs_with_abstract
    FROM '{ROOT}/data/pairs/pairs.parquet' p LEFT JOIN r USING (edge_id, PMID) GROUP BY ALL ORDER BY 1, 3 DESC""").df()
t.to_csv(f"{ROOT}/results/tables/relation_types.csv", index=False)
print(t.to_string(index=False))
print("matched:", round(100 * t[t.relation != "(no match)"].pairs.sum() / t.pairs.sum(), 2), "% of pairs")
