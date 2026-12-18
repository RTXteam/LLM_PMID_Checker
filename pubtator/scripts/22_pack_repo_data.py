"""Pack the samples, grades and LLM verdicts into small files that are kept in git.

  python -I scripts/22_pack_repo_data.py                     everything for the gpt-oss evaluation
  python -I scripts/22_pack_repo_data.py --model qwen3.8-27b   verdicts of one compared model

00b_restore_repo_data.py turns these files back into the layout the other scripts use.
No abstracts are stored (copyright), only a checksum of each text, so that re-fetched abstracts can be verified.
The LLM's written reasoning is left out for size.

Output: sample/pairs.parquet            122,961 (edge, PMID) pairs and which samples they belong to
        sample/control.parquet          2,087 deliberately wrong triples
        sample/entities.parquet         name, category and description of the 31,642 nodes used
        sample/names.parquet            the synonym lists of these nodes, as given to the LLM
        sample/abstracts.parquet        PMID, length and first 8 bytes of the SHA-256 of "title<newline>abstract"
        sample/judge_check/*            names for the 219 labeled triples
        sample/population.csv           number of pairs and edges per predicate in the whole KGX
        grades/astra_6.3_max.csv        the 140 blind grades
        verdicts/<model>.parquet        run, row of the pair, verdict, entity-mention flags
        verdicts/labeled.csv            verdicts on the labeled triples (labeled_<model>.csv for a compared model)
"""
import argparse
import csv
import glob
import json
import os
import shutil
import sqlite3

import duckdb
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = ["subject_curie", "predicate", "object_curie", "PMID"]
S = f"{ROOT}/data/samples"
ap = argparse.ArgumentParser()
ap.add_argument("--model")
ap.add_argument("--predicates", action="store_true", help="pack the predicate-mapping experiment")
ap.add_argument("--out", default=ROOT, help="folder that receives sample/, grades/ and verdicts/")
args = ap.parse_args()
for d in ("sample/judge_check", "grades", "verdicts"):
    os.makedirs(f"{args.out}/{d}", exist_ok=True)
con = duckdb.connect()
con.execute("SET threads=32")


def pack_runs(runs, target):
    """runs: name in the packed file -> folder with shard*.db. Pairs are stored by their row in pairs/control.parquet."""
    pairs = con.sql(f"SELECT row, {', '.join(KEY)} FROM '{args.out}/sample/pairs.parquet'").df()
    control = con.sql(f"SELECT row, {', '.join(KEY)} FROM '{args.out}/sample/control.parquet'").df()
    frames = []
    for name, folder in runs.items():
        d = pd.concat([pd.read_sql(f"SELECT {', '.join(KEY)}, support, subject_mentioned = 'True' AS subject_mentioned, object_mentioned = 'True' AS object_mentioned "
                                   "FROM evaluations", sqlite3.connect(f"file:{f}?mode=ro", uri=True)) for f in sorted(glob.glob(f"{folder}/shard*.db"))])
        m = d.merge(control if "control" in name else pairs, on=KEY)
        assert len(m) == len(d), name
        frames.append(m.assign(run=name)[["run", "row", "support", "subject_mentioned", "object_mentioned"]].sort_values("row"))
    v = pd.concat(frames)
    v = v.astype({"row": "int32", "subject_mentioned": bool, "object_mentioned": bool})
    con.register("v", v)
    con.execute(f"COPY (SELECT * FROM v ORDER BY run, row) TO '{target}' (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 19)")
    print(os.path.basename(target), f"{len(v):,} verdicts, {v.run.nunique()} runs, {os.path.getsize(target) / 1e6:.1f} MB")


J = f"{ROOT}/results/judgments"
if args.predicates:
    # arms are stored by their row in predicate_arms.parquet (pandas preserves the file order)
    arms = pd.read_parquet(f"{S}/predicate_arms.parquet").reset_index().rename(columns={"index": "row"})
    d = pd.concat([pd.read_sql("SELECT subject_curie, predicate, object_curie, PMID, support, subject_mentioned = 'True' AS subject_mentioned, "
                               "object_mentioned = 'True' AS object_mentioned FROM evaluations", sqlite3.connect(f"file:{f}?mode=ro", uri=True))
                   for f in sorted(glob.glob(f"{J}/predicates/r01/shard*.db"))])
    m = d.merge(arms[["row"] + KEY], on=KEY)
    assert len(m) == len(d), "verdicts did not all map to an arm"
    v = m[["row", "support", "subject_mentioned", "object_mentioned"]].astype({"row": "int32", "subject_mentioned": bool, "object_mentioned": bool}).sort_values("row")
    v.to_parquet(f"{args.out}/verdicts/predicates.parquet", compression="zstd", compression_level=19, index=False)
    shutil.copy(f"{S}/predicate_arms.parquet", f"{args.out}/sample/predicate_arms.parquet")
    print(f"predicates.parquet {len(v):,} verdicts, {os.path.getsize(args.out + '/verdicts/predicates.parquet') / 1e6:.2f} MB")
    raise SystemExit

if args.model:
    base = f"{J}/models/{args.model}"
    runs = {os.path.relpath(d, base): d for d in sorted(glob.glob(f"{base}/control") + glob.glob(f"{base}/*/r*")) if glob.glob(f"{d}/shard*.db")}
    pack_runs(runs, f"{args.out}/verdicts/{args.model}.parquet")
    pd.read_sql("SELECT subject_curie, predicate, object_curie, PMID, ground_truth, support FROM evaluations", sqlite3.connect(f"{base}/labeled.db")).assign(
        run=args.model).to_csv(f"{args.out}/verdicts/labeled_{args.model}.csv", index=False)
    raise SystemExit

con.execute(f"""COPY (
    WITH u AS (SELECT * FROM '{S}/judge_input.parquet')
    SELECT (row_number() OVER (ORDER BY u.subject_curie, u.predicate, u.object_curie, u.PMID))::INTEGER AS row, u.subject_curie, u.predicate, u.object_curie, u.PMID,
        u.edge_id::UUID AS edge_id, coalesce(p.original_subject, e.original_subject) AS original_subject, coalesce(p.original_object, e.original_object) AS original_object,
        coalesce(p.n_pmids, e.n_pmids)::INTEGER AS n_pmids, p.edge_id IS NOT NULL AS in_pairs, e.edge_id IS NOT NULL AS in_edges, e.n_abstracts::INTEGER AS n_abstracts,
        c.edge_id IS NOT NULL AS in_compare, c.subject_mentions, c.object_mentions, b.item::INTEGER AS blind_item
    FROM u LEFT JOIN '{S}/pairs.parquet' p USING (edge_id, PMID) LEFT JOIN '{S}/edges.parquet' e USING (edge_id, PMID)
    LEFT JOIN '{S}/compare_mentions.parquet' c USING (edge_id, PMID) LEFT JOIN '{S}/blind_items.parquet' b USING (edge_id, PMID) ORDER BY row)
    TO '{args.out}/sample/pairs.parquet' (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 19)""")
con.execute(f"""COPY (SELECT (row_number() OVER (ORDER BY subject_curie, predicate, object_curie, PMID))::INTEGER AS row, * REPLACE (edge_id::UUID AS edge_id)
    FROM '{S}/control.parquet' ORDER BY row) TO '{args.out}/sample/control.parquet' (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 19)""")
used = {c for r in con.sql(f"SELECT subject_curie, object_curie FROM '{S}/judge_input.parquet' UNION ALL SELECT subject_curie, object_curie FROM '{S}/control.parquet'").fetchall() for c in r}
nodes = []
with open(f"{ROOT}/data/nodes.jsonl") as fh:
    for line in fh:
        n = json.loads(line)
        if n["id"] in used or not used.isdisjoint(n.get("equivalent_identifiers", [])):
            nodes.append((n["id"], n["name"], n["category"], n.get("description"), [e for e in dict.fromkeys(n.get("equivalent_identifiers", [])) if e in used and e != n["id"]]))
pd.DataFrame(nodes, columns=["id", "name", "category", "description", "equivalent_identifiers"]).to_parquet(f"{args.out}/sample/entities.parquet", compression="zstd", compression_level=19, index=False)
keep = used | {n[0] for n in nodes}
names = None
for column, path in {"node_normalizer": "curie_all_names", "main": "curie_names_enriched", "babel_only": "curie_names_babel_only", "fullest": "curie_names_babel"}.items():
    t = pd.read_csv(f"{ROOT}/data/names/{path}.tsv", sep="\t", keep_default_na=False, quoting=csv.QUOTE_MINIMAL).rename(columns={"all_names": column})
    t = t[t.curie_id.isin(keep)]
    names = t if names is None else names.merge(t, on="curie_id")
names.to_parquet(f"{args.out}/sample/names.parquet", compression="zstd", compression_level=19, index=False)
con.execute(f"""COPY (SELECT pmid::INTEGER AS pmid, length(abstract)::INTEGER AS abstract_chars, unhex(substr(sha256(title || chr(10) || abstract), 1, 16)) AS sha256_first8
    FROM '{ROOT}/data/abstracts/abstracts.parquet' WHERE 'PMID:' || pmid IN (SELECT PMID FROM '{S}/judge_input.parquet') ORDER BY pmid)
    TO '{args.out}/sample/abstracts.parquet' (FORMAT parquet, COMPRESSION zstd)""")
shutil.copy(f"{ROOT}/results/population.csv", f"{args.out}/sample/population.csv")
for f in ("nodes.jsonl", "curie_all_names.tsv", "curie_names_babel.tsv"):
    shutil.copy(f"{ROOT}/data/judge_check/{f}", f"{args.out}/sample/judge_check/{f}")

g = pd.read_excel(f"{ROOT}/grading/blind_grading.xlsx", sheet_name="Grade")
items = con.sql(f"SELECT item, {', '.join(KEY)} FROM '{S}/blind_items.parquet'").df()
g = items.merge(pd.DataFrame(dict(item=g["#"], verdict=g["Your verdict"].str.strip().str.lower(), reason=g["If not yes: main reason"], notes=g["Notes"])), on="item").sort_values("item")
g.to_csv(f"{args.out}/grades/astra_6.3_max.csv", index=False)

runs = {r: f"{J}/{r}" for r in ("main_120b", "upstream_120b", "title_120b", "title_syn_20b", "repeat_120b", "babel_120b", "babel_only_120b", "mentions_120b", "pubtator_defs_120b",
                                "control_basic", "control_enriched", "control_babel")}
runs |= {os.path.relpath(d, J): d for d in sorted(glob.glob(f"{J}/votes/*/r*"))}
pack_runs(runs, f"{args.out}/verdicts/gpt-oss.parquet")
rows = [pd.read_sql("SELECT subject_curie, predicate, object_curie, PMID, ground_truth, support FROM evaluations", sqlite3.connect(f)).assign(run=os.path.basename(f)[:-3])
        for f in sorted(glob.glob(f"{ROOT}/results/judge_check/*.db"))]
pd.concat(rows).to_csv(f"{args.out}/verdicts/labeled.csv", index=False)
