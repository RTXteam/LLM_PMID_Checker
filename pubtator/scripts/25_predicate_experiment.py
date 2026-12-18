"""Build the inputs of the predicate experiment: the same pairs judged under different predicates.

For each PubTator relation type, a random set of pairs from the main sample (up to N_PER_RELATION) is judged once
under every candidate predicate listed in inputs/predicate_candidates.tsv:
  current      the Biolink predicate the ingest maps the relation to (translator-ingests, pubtator/mappings.py)
  pubtator     PubTator's own relation type, with PubTator's own definition (PubTator3 tutorial, Table 2)
  alternative  other Biolink predicates (Biolink 4.4.3) whose domain and range fit the relation's entity types;
               "qualified:" stands for biolink:affects with object aspect "activity_or_abundance" and an
               object direction qualifier, Biolink's way of saying "increases / decreases"
  baseline     biolink:related_to, the weakest Biolink predicate
Candidates restricted to some entity types (columns subject_type, object_type) are only used for those pairs.

Output: inputs/predicate_definitions.tsv          definitions shown to the LLM (column predicate, description)
        data/samples/predicate_pairs.parquet      the sampled pairs with their relation type
        data/samples/predicate_arms.parquet       one row per (pair, candidate predicate): the input of the LLM run
"""
import csv
import os
import urllib.request

import duckdb
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_PER_RELATION, SEED = 2500, "predicates-v1"
BIOLINK = f"{ROOT}/data/biolink/biolink-model-v4.4.3.yaml"
PUBTATOR = {  # PubTator3 tutorial (https://www.ncbi.nlm.nih.gov/research/pubtator3/tutorial), Table 2, verbatim
    "associate": "The associated relation with no specific description. This type applies to various entity pairs.",
    "cause": "A positive correlation exists when the status of one entity tends to increase (or decrease) as the other increase (or decreases). This type includes chemical-induced diseases and genetic diseases caused by variants.",
    "drug_interact": "A pharmacodynamic interaction between two chemicals that results in an array of side effects.",
    "inhibit": "A negative correlation exists when the status of the two entities tends to be opposite. This type includes disease-gene and chemical-variant.",
    "interact": "Physical interaction, like protein-binding. This type includes gene-gene, gene-chemical, chemical-variant.",
    "negative_correlate": "A negative correlation exists when the status of the two entities tends to be opposite. This type includes chemical-gene, chemical co-expression, and gene co-expression.",
    "positive_correlate": "A positive correlation exists when the status of one entity tends to increase (or decrease) as the other increase (or decreases). This type includes chemical-gene, chemical co-expression, and gene co-expression.",
    "stimulate": "A positive correlation exists when the status of one entity tends to increase (or decrease) as the other increase (or decreases). This type includes disease-gene and disease-variant.",
    "treat": "A chemical/drug treats a disease.",
}
if not os.path.exists(BIOLINK):
    os.makedirs(os.path.dirname(BIOLINK), exist_ok=True)
    urllib.request.urlretrieve("https://raw.githubusercontent.com/biolink/biolink-model/v4.4.3/biolink-model.yaml", BIOLINK)
slots = yaml.safe_load(open(BIOLINK))["slots"]
describe = lambda name: " ".join((slots[name.replace("_", " ")].get("description") or "").split())
affects = describe("affects")

cand = pd.read_csv(f"{ROOT}/inputs/predicate_candidates.tsv", sep="\t")
definitions = {}
for p in cand.predicate.unique():
    prefix, name = p.split(":", 1)
    if prefix == "biolink":
        definitions[p] = describe(name)
    elif prefix == "pubtator":
        definitions[p] = PUBTATOR[name]
    else:
        direction = "increased" if name.startswith("increases") else "decreased"
        definitions[p] = (f"Biolink 'affects' qualified with object aspect 'activity or abundance' and object direction '{direction}': the subject "
                          f"{name.split('_', 1)[0]} the activity or the abundance (amount) of the object. Definition of 'affects': {affects}")
with open(f"{ROOT}/inputs/predicate_definitions.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t", lineterminator="\n")
    w.writerow(["predicate", "description"])
    w.writerows(sorted(definitions.items()))

con = duckdb.connect()
con.execute(f"""CREATE TABLE kind AS SELECT id, CASE WHEN list_contains(category, 'biolink:Gene') OR list_contains(category, 'biolink:Protein') THEN 'gene'
    WHEN list_contains(category, 'biolink:DiseaseOrPhenotypicFeature') THEN 'disease' WHEN list_contains(category, 'biolink:ChemicalEntity') THEN 'chemical' ELSE 'other' END AS t
    FROM read_json('{ROOT}/data/nodes.jsonl', format='newline_delimited', columns={{id:'VARCHAR', category:'VARCHAR[]'}})""")
con.execute(f"""COPY (
    SELECT p.subject_curie, p.predicate AS kgx_predicate, p.object_curie, p.PMID, p.edge_id, r.relation, s.t AS subject_type, o.t AS object_type
    FROM '{ROOT}/data/samples/pairs.parquet' p JOIN '{ROOT}/data/pairs/pair_relations.parquet' r USING (edge_id, PMID)
    JOIN kind s ON s.id = p.subject_curie JOIN kind o ON o.id = p.object_curie
    QUALIFY count(*) OVER (PARTITION BY p.edge_id, p.PMID) = 1
        AND row_number() OVER (PARTITION BY r.relation ORDER BY md5('{SEED}|' || p.edge_id || p.PMID)) <= {N_PER_RELATION}
    ORDER BY r.relation, md5('{SEED}|' || p.edge_id || p.PMID)) TO '{ROOT}/data/samples/predicate_pairs.parquet' (FORMAT parquet)""")
pairs = con.sql(f"SELECT * FROM '{ROOT}/data/samples/predicate_pairs.parquet'").df()
arms = pairs.merge(cand, on="relation", suffixes=("", "_c"))
arms = arms[((arms.subject_type_c == "*") | (arms.subject_type_c == arms.subject_type)) & ((arms.object_type_c == "*") | (arms.object_type_c == arms.object_type))]
arms = arms.rename(columns={"predicate": "arm"}).assign(predicate=lambda d: d.arm)
arms = arms[["subject_curie", "predicate", "object_curie", "PMID", "edge_id", "kgx_predicate", "relation", "role", "subject_type", "object_type"]]
arms = arms.sample(frac=1, random_state=0)                        # spread the arms of one pair over the run
arms.to_parquet(f"{ROOT}/data/samples/predicate_arms.parquet", index=False)
print(pairs.relation.value_counts().to_string())
print(f"{len(arms):,} judgments; arms per relation:", arms.groupby("relation").predicate.nunique().to_dict())
