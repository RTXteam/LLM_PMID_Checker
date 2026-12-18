"""Turn the files kept in git (sample/, verdicts/) back into the layout the other scripts use.

After this, the analysis scripts run without the KGX, PubMed or a GPU; see README.md.
Files that already exist are not overwritten.

Output: data/samples/*.parquet, data/nodes.jsonl and data/names/*.tsv (only the nodes used by the samples),
        data/judge_check/*, results/population.csv, results/judgments/**/shard0.db, results/judge_check/*.db
        (without the LLM's reasoning, which is not kept in git)
"""
import glob
import json
import os
import shutil
import sqlite3

import duckdb
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S, KEYS = f"{ROOT}/data/samples", "subject_curie, predicate, object_curie, PMID"
PAIRS, CONTROL = f"'{ROOT}/sample/pairs.parquet'", f"'{ROOT}/sample/control.parquet'"
for d in ("data/samples", "data/names", "data/judge_check", "results/judgments", "results/judge_check", "results/tables"):
    os.makedirs(f"{ROOT}/{d}", exist_ok=True)
con = duckdb.connect()


def restore(path, sql):
    if not os.path.exists(path):
        con.execute(f"COPY ({sql}) TO '{path}' (FORMAT parquet)")


full = f"""edge_id::VARCHAR AS edge_id, subject_curie, predicate, object_curie, original_subject, original_object, n_pmids::BIGINT AS n_pmids, PMID,
           true AS has_abstract, true AS has_title"""
restore(f"{S}/pairs.parquet", f"SELECT {full} FROM {PAIRS} WHERE in_pairs")
restore(f"{S}/edges.parquet", f"SELECT {full}, n_abstracts::BIGINT AS n_abstracts FROM {PAIRS} WHERE in_edges")
restore(f"{S}/judge_input.parquet", f"SELECT {KEYS}, edge_id::VARCHAR AS edge_id FROM {PAIRS} ORDER BY md5(edge_id::VARCHAR || PMID)")
restore(f"{S}/compare.parquet", f"SELECT {KEYS}, edge_id::VARCHAR AS edge_id FROM {PAIRS} WHERE in_compare")
restore(f"{S}/compare_mentions.parquet", f"SELECT {KEYS}, edge_id::VARCHAR AS edge_id, subject_mentions, object_mentions FROM {PAIRS} WHERE in_compare")
restore(f"{S}/pairs_rest.parquet", f"SELECT {KEYS}, edge_id::VARCHAR AS edge_id FROM {PAIRS} WHERE in_pairs AND NOT in_compare")
restore(f"{S}/control.parquet", f"SELECT * EXCLUDE (row) REPLACE (edge_id::VARCHAR AS edge_id) FROM {CONTROL}")
restore(f"{S}/blind_items.parquet", f"SELECT blind_item::BIGINT AS item, {KEYS}, edge_id::VARCHAR AS edge_id FROM {PAIRS} WHERE blind_item IS NOT NULL ORDER BY item")

entities = pd.read_parquet(f"{ROOT}/sample/entities.parquet")
if not os.path.exists(f"{ROOT}/data/nodes.jsonl"):
    with open(f"{ROOT}/data/nodes.jsonl", "w") as fh:
        for n in entities.itertuples():
            rec = dict(id=n.id, category=list(n.category), name=n.name, equivalent_identifiers=list(n.equivalent_identifiers))
            if isinstance(n.description, str):
                rec["description"] = n.description
            fh.write(json.dumps(rec) + "\n")
names = pd.read_parquet(f"{ROOT}/sample/names.parquet")
for column, path in {"node_normalizer": "curie_all_names", "main": "curie_names_enriched", "babel_only": "curie_names_babel_only", "fullest": "curie_names_babel"}.items():
    out = f"{ROOT}/data/names/{path}.tsv"
    if not os.path.exists(out):
        names[["curie_id", column]].rename(columns={column: "all_names"}).to_csv(out, sep="\t", index=False)
if not os.path.exists(f"{ROOT}/results/population.csv"):
    shutil.copy(f"{ROOT}/sample/population.csv", f"{ROOT}/results/population.csv")
for f in glob.glob(f"{ROOT}/sample/judge_check/*"):
    if not os.path.exists(f"{ROOT}/data/judge_check/{os.path.basename(f)}"):
        shutil.copy(f, f"{ROOT}/data/judge_check/")

label = dict(zip(entities.id, entities.name))
for path in sorted(glob.glob(f"{ROOT}/verdicts/*.parquet")):
    if os.path.basename(path) == "predicates.parquet":
        continue  # the predicate experiment is restored below, not as a model
    model = os.path.basename(path)[:-8]
    prefix = "" if model == "gpt-oss" else f"models/{model}/"
    for (run,) in con.execute(f"SELECT DISTINCT run FROM '{path}' ORDER BY run").fetchall():
        folder = f"{ROOT}/results/judgments/{prefix}{run}"
        if glob.glob(f"{folder}/shard*.db"):
            continue
        d = con.execute(f"""SELECT {KEYS}, support, CASE WHEN subject_mentioned THEN 'True' ELSE 'False' END AS subject_mentioned,
            CASE WHEN object_mentioned THEN 'True' ELSE 'False' END AS object_mentioned, CASE WHEN support = 'yes' THEN 'True' ELSE 'False' END AS predicted
            FROM '{path}' v JOIN {CONTROL if 'control' in run else PAIRS} p USING (row) WHERE run = '{run}' ORDER BY row""").df()
        d["subject_name"], d["object_name"], d["reasoning"] = d.subject_curie.map(label), d.object_curie.map(label), "(not kept in git)"
        os.makedirs(folder, exist_ok=True)
        with sqlite3.connect(f"{folder}/shard0.db") as db:
            d.to_sql("evaluations", db, index=False)
for path in sorted(glob.glob(f"{ROOT}/verdicts/labeled*.csv")):
    for run, d in pd.read_csv(path, dtype=str).groupby("run"):
        compared = os.path.basename(path) != "labeled.csv"
        out = f"{ROOT}/results/judgments/models/{run}/labeled.db" if compared else f"{ROOT}/results/judge_check/{run}.db"
        if not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with sqlite3.connect(out) as db:
                d.drop(columns="run").to_sql("evaluations", db, index=False)
# predicate-mapping experiment: rebuild results/judgments/predicates/r01 and data/samples/predicate_arms.parquet
pp, pv = f"{ROOT}/sample/predicate_arms.parquet", f"{ROOT}/verdicts/predicates.parquet"
if os.path.exists(pp) and os.path.exists(pv):
    if not os.path.exists(f"{S}/predicate_arms.parquet"):
        shutil.copy(pp, f"{S}/predicate_arms.parquet")
    folder = f"{ROOT}/results/judgments/predicates/r01"
    if not glob.glob(f"{folder}/shard*.db"):
        arms = pd.read_parquet(pp).reset_index().rename(columns={"index": "row"})
        v = pd.read_parquet(pv)
        d = v.merge(arms[["row", "subject_curie", "predicate", "object_curie", "PMID"]], on="row").sort_values("row")
        for c in ("subject_mentioned", "object_mentioned"):
            d[c] = d[c].map({True: "True", False: "False"})
        d["predicted"] = (d.support == "yes").map({True: "True", False: "False"})
        d["subject_name"], d["object_name"], d["reasoning"] = "", "", "(not kept in git)"
        os.makedirs(folder, exist_ok=True)
        with sqlite3.connect(f"{folder}/shard0.db") as db:
            d.drop(columns="row").to_sql("evaluations", db, index=False)
print("restored")
