"""Check the PubTator KGX dump for problems worth reporting to the ingest group.

Everything is counted over the whole dump (no sampling, no LLM).
Output: results/tables/kgx_audit.csv             one row per check
        results/tables/kgx_mislabeled_nodes.csv  nodes whose name denotes another concept than
                                                 the one PubTator tagged (hand-picked, see below)
        results/tables/kgx_merged_concepts.csv   nodes that absorb several PubTator concepts
"""
import json
import os
import urllib.request

import duckdb
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = f"{ROOT}/results/tables"
con = duckdb.connect()
con.execute("SET threads=48; SET memory_limit='300GB'")
con.execute(f"SET temp_directory='{ROOT}/.cache/tmp/duckdb'")
con.execute(f"CREATE VIEW p AS SELECT * FROM '{ROOT}/data/pairs/pairs.parquet'")
con.execute("CREATE TABLE e AS SELECT DISTINCT ON (edge_id) * FROM p")
con.execute(f"""CREATE TABLE n AS SELECT id, name, category, equivalent_identifiers AS eq FROM read_json(
    '{ROOT}/data/nodes.jsonl', format='newline_delimited', columns={{id:'VARCHAR', name:'VARCHAR',
    category:'VARCHAR[]', equivalent_identifiers:'VARCHAR[]'}})""")
con.execute("CREATE TABLE uses AS SELECT c, o, count(*) AS pairs FROM (SELECT subject_curie AS c, original_subject AS o FROM p "
            "UNION ALL SELECT object_curie, original_object FROM p) GROUP BY ALL")
one = lambda sql: con.execute(sql).fetchone()[0]
checks = []


def check(name, sql, unit):
    checks.append(dict(check=name, count=one(sql), unit=unit))


# structure
check("edges", "SELECT count(*) FROM e", "edges")
check("edges whose subject or object is missing from nodes.jsonl",
      "SELECT count(*) FROM e WHERE subject_curie NOT IN (SELECT id FROM n) OR object_curie NOT IN (SELECT id FROM n)", "edges")
check("nodes used by no edge", "SELECT count(*) FROM n WHERE id NOT IN (SELECT c FROM uses)", "nodes")
check("duplicate (subject, predicate, object) triples",
      "SELECT count(*) - count(DISTINCT (subject_curie, predicate, object_curie)) FROM e", "edges")
check("nodes with repeated entries in equivalent_identifiers", "SELECT count(*) FROM n WHERE len(eq) <> len(list_distinct(eq))", "nodes")
check("self-loops: subject = object, always from two different PubTator concepts",
      "SELECT count(*) FROM e WHERE subject_curie = object_curie AND original_subject <> original_object", "edges")
check("symmetric predicates stored in both directions (A-B and B-A)",
      """SELECT count(*) // 2 FROM e a JOIN e b ON a.subject_curie = b.object_curie AND a.object_curie = b.subject_curie
         AND a.predicate = b.predicate WHERE a.subject_curie <> a.object_curie
         AND a.predicate NOT LIKE '%treats%' AND a.predicate <> 'biolink:causes'""", "edge pairs")
check("same two nodes positively AND negatively correlated, citing the same PMID",
      """SELECT count(*) FROM (SELECT least(subject_curie, object_curie) a, greatest(subject_curie, object_curie) b, PMID
         FROM p WHERE predicate LIKE '%correlated_with' GROUP BY ALL HAVING count(DISTINCT predicate) = 2)""", "(pair, PMID)")
# nodes
check("nodes named only by a number (the gene symbol is missing)", "SELECT count(*) FROM n WHERE regexp_matches(name, '^[0-9]+$')", "nodes")
check("  ... (edge, PMID) pairs that use them",
      "SELECT count(*) FROM p WHERE subject_curie IN (SELECT id FROM n WHERE regexp_matches(name, '^[0-9]+$')) "
      "OR object_curie IN (SELECT id FROM n WHERE regexp_matches(name, '^[0-9]+$'))", "pairs")
check("nodes that merge two or more PubTator concepts", "SELECT count(*) FROM (SELECT c FROM uses GROUP BY c HAVING count(*) > 1)", "nodes")
check("  ... (edge, PMID) pairs with at least one such node",
      """WITH m AS (SELECT c FROM uses GROUP BY c HAVING count(*) > 1)
         SELECT count(*) FROM p WHERE subject_curie IN (FROM m) OR object_curie IN (FROM m)""", "pairs")
# categories
is_chem = "list_contains(category, 'biolink:ChemicalEntity')"
check("'treats...' edges whose subject is not a ChemicalEntity (mostly proteins)",
      f"SELECT count(*) FROM e JOIN n ON id = subject_curie WHERE predicate LIKE '%treat' AND NOT {is_chem}", "edges")
check("'causes' edges whose subject is not a ChemicalEntity (mostly proteins)",
      f"SELECT count(*) FROM e JOIN n ON id = subject_curie WHERE predicate = 'biolink:causes' AND NOT {is_chem}", "edges")
# publications
check("cited PMIDs that are not in PubMed (bulk files of 2026-11-03)",
      f"SELECT count(*) FROM '{ROOT}/data/abstracts/abstracts.parquet' WHERE not_in_pubmed_files", "PMIDs")
check("cited PMIDs that PubMed has deleted", f"SELECT count(*) FROM '{ROOT}/data/abstracts/abstracts.parquet' WHERE deleted", "PMIDs")
check("edges with no PMID that resolves in PubMed", "SELECT count(*) FROM (SELECT edge_id FROM p GROUP BY 1 HAVING NOT bool_or(has_title))", "edges")
check("edges whose PMIDs all lack an abstract", "SELECT count(*) FROM (SELECT edge_id FROM p GROUP BY 1 HAVING NOT bool_or(has_abstract))", "edges")
# COX-2: the official symbol COX2 belongs to the mitochondrial gene; papers usually mean PTGS2
con.execute(f"""CREATE TABLE cox AS SELECT DISTINCT p.PMID, lower(a.title || ' ' || a.abstract) AS t
    FROM p JOIN '{ROOT}/data/abstracts/abstracts.parquet' a ON substr(p.PMID, 6)::BIGINT = a.pmid
    WHERE 'NCBIGene:4513' IN (subject_curie, object_curie) AND has_abstract""")
check("PMIDs linked to MT-CO2 (NCBIGene:4513)", "SELECT count(*) FROM cox", "PMIDs")
check("  ... whose text mentions cyclooxygenase / prostaglandin and not cytochrome c oxidase or mitochondria",
      "SELECT count(*) FROM cox WHERE regexp_matches(t, 'cyclo-?oxygenase|prostaglandin') AND NOT regexp_matches(t, 'cytochrome c? ?-?oxidase|cytochrome oxidase|mitochondri')", "PMIDs")
df = pd.DataFrame(checks)
df.to_csv(f"{TAB}/kgx_audit.csv", index=False)
print(df.to_string(index=False, max_colwidth=110))

# ---- node names. Picked by hand from results/tables/node_label_check.csv (the most used nodes
# whose name is not a MeSH term of the tagged concept); harmless variants ("oxygen atom") left out.
PICKED = """CHEBI:16412 MESH:D008070|CHEBI:16240 MESH:D006861|MONDO:0001386 MESH:D012640|CHEBI:27594 MESH:D002244
MONDO:0005559 MESH:D009410|CHEBI:27300 MESH:D014807|CHEBI:27300 MESH:D002762|MONDO:0007915 MESH:D008180|UNII:L2N7Z24B30 MESH:D008094
MONDO:0024327 MESH:D051436|MONDO:0000751 MESH:D002583|CHEBI:27594 MESH:D002606|MONDO:0005385 MESH:D014652|MONDO:0004979 MESH:D016535
MONDO:0008487 MESH:D011085|CHEBI:17196 MESH:C005855|CHEBI:16335 MESH:D000249|CHEBI:18248 MESH:D013193|CHEBI:30742 MESH:D019855""".replace("\n", "|").split("|")


def normalize_now(ids, drug_chemical):
    """Node name that today's Node Normalizer gives for each PubTator concept."""
    body = json.dumps(dict(curies=ids, conflate=True, drug_chemical_conflate=drug_chemical)).encode()
    req = urllib.request.Request("https://nodenormalization-sri.renci.org/get_normalized_nodes", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        ans = json.load(r)
    return {i: f"{ans[i]['id'].get('label')} ({ans[i]['id']['identifier']})" if ans.get(i) else "not found" for i in ids}


check_file = pd.read_csv(f"{TAB}/node_label_check.csv")
check_file["pick"] = check_file.curie + " " + check_file.original
bad = check_file[check_file.pick.isin(PICKED)].drop(columns="pick")
bad["today"] = bad.original.map(normalize_now(bad.original.tolist(), False))
bad["today_with_drug_chemical_conflation"] = bad.original.map(normalize_now(bad.original.tolist(), True))
bad = bad[["pubtator_concept", "original", "kg_name", "curie", "pairs", "today", "today_with_drug_chemical_conflation"]]
bad.to_csv(f"{TAB}/kgx_mislabeled_nodes.csv", index=False)
print(f"\n{len(bad)} of {len(PICKED)} picked nodes found\n", bad.to_string(index=False, max_colwidth=40))

merged = con.execute("""SELECT c AS curie, name AS kg_name, count(*) AS concepts_merged, sum(pairs)::BIGINT AS pairs,
    string_agg(o || ' (' || pairs || ')', '; ' ORDER BY pairs DESC) AS pubtator_concepts
    FROM uses JOIN n ON id = c GROUP BY c, name HAVING count(*) > 1 ORDER BY sum(pairs) - max(pairs) DESC""").df()
merged.to_csv(f"{TAB}/kgx_merged_concepts.csv", index=False)
