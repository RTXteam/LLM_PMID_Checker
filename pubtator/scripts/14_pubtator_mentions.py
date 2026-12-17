"""Link every judged pair to the exact words PubTator tagged for its subject and object.

Input : data/pubtator_mentions/*.gz, data/samples/{pairs,compare}.parquet, main-run judgments
Output: data/samples/mentions.parquet                 (PMID, original concept id, tagged words)
        data/samples/compare_mentions.parquet         "compare" + subject_mentions / object_mentions columns
        results/tables/tagged_words_not_mentioned.csv tagged words behind "entity not mentioned" verdicts
        results/tables/tagged_words_summary.csv       are the tagged words in each synonym list?
"""
import csv
import glob
import os
import re
import sqlite3

import duckdb
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB, S = f"{ROOT}/results/tables", f"{ROOT}/data/samples"
KEY = ["subject_curie", "predicate", "object_curie", "PMID"]
con = duckdb.connect()
con.execute("SET threads=64; SET memory_limit='300GB'")
con.execute(f"""CREATE TABLE want AS SELECT DISTINCT substr(PMID, 6) AS pmid, unnest([original_subject, original_object]) AS original
    FROM '{ROOT}/data/pairs/pairs.parquet' SEMI JOIN '{S}/judge_input.parquet' USING (edge_id, PMID)""")
for kind in ("chemical", "disease", "gene"):
    prefix = "'NCBIGene:' || " if kind == "gene" else ""
    con.execute(f"""CREATE TABLE {kind} AS SELECT w.pmid, w.original, string_agg(m.words, '|') AS words FROM (
        SELECT pmid, {prefix}unnest(string_split(id, ';')) AS original, words
        FROM read_csv('{ROOT}/data/pubtator_mentions/{kind}2pubtator3.gz', delim='\\t', header=false, quote='', escape='', ignore_errors=true,
             columns={{'pmid':'VARCHAR','type':'VARCHAR','id':'VARCHAR','words':'VARCHAR','resource':'VARCHAR'}}, auto_detect=false)
        WHERE pmid IN (SELECT pmid FROM want)) m JOIN want w USING (pmid, original) GROUP BY ALL""")
con.execute(f"""COPY (SELECT 'PMID:' || pmid AS PMID, original, string_agg(words, '|') AS words
    FROM (FROM chemical UNION ALL FROM disease UNION ALL FROM gene) GROUP BY ALL) TO '{S}/mentions.parquet' (FORMAT parquet)""")
con.execute(f"""COPY (SELECT c.*, coalesce(s.words, '') AS subject_mentions, coalesce(o.words, '') AS object_mentions
    FROM '{S}/compare.parquet' c JOIN '{ROOT}/data/pairs/pairs.parquet' p USING (edge_id, PMID)
    LEFT JOIN '{S}/mentions.parquet' s ON s.PMID = c.PMID AND s.original = p.original_subject
    LEFT JOIN '{S}/mentions.parquet' o ON o.PMID = c.PMID AND o.original = p.original_object)
    TO '{S}/compare_mentions.parquet' (FORMAT parquet)""")

pairs = con.sql(f"""SELECT p.*, s.words AS s_words, o.words AS o_words FROM '{S}/pairs.parquet' p
    LEFT JOIN '{S}/mentions.parquet' s ON s.PMID = p.PMID AND s.original = p.original_subject
    LEFT JOIN '{S}/mentions.parquet' o ON o.PMID = p.PMID AND o.original = p.original_object""").df()
llm = pd.concat([pd.read_sql("SELECT subject_curie, predicate, object_curie, PMID, support, subject_mentioned, object_mentioned FROM evaluations",
                             sqlite3.connect(f)) for f in glob.glob(f"{ROOT}/results/judgments/main_120b/shard*.db")])
pairs = pairs.merge(llm, on=KEY)
pop = pd.read_csv(f"{ROOT}/results/population.csv").set_index("predicate").pairs_with_abstract
pairs["weight"] = pairs.predicate.map(pop) / pairs.predicate.map(pairs.predicate.value_counts())
label = dict(con.sql(f"SELECT id, name FROM read_json('{ROOT}/data/nodes.jsonl', format='newline_delimited', columns={{id:'VARCHAR', name:'VARCHAR'}})").fetchall())
ends = pd.concat([pd.DataFrame(dict(curie=pairs[f"{e}_curie"], original=pairs[f"original_{e}"], words=pairs[f"{e[0]}_words"], weight=pairs.weight,
                                    mentioned=pairs[f"{e}_mentioned"].str.lower() == "true")) for e in ("subject", "object")], ignore_index=True)
ends = ends[ends.words.notna()]
share = lambda mask: 100 * (mask * ends.weight).sum() / ends.weight.sum()
print(f"entity slots with PubTator's tagged words in the current release: {len(ends):,} of {2 * len(pairs):,}")

norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
rows = []
for name, path in {"Node Normalizer labels": "curie_all_names.tsv", "+ MeSH / NCBI Gene": "curie_names_enriched.tsv",
                   "Node Normalizer + Babel only": "curie_names_babel_only.tsv", "+ MeSH / NCBI Gene + Babel": "curie_names_babel.tsv"}.items():
    t = pd.read_csv(f"{ROOT}/data/names/{path}", sep="\t", keep_default_na=False, quoting=csv.QUOTE_MINIMAL).set_index("curie_id").all_names
    known = {c: {norm(n) for n in [label[c]] + t.get(c, "").split("|")} for c in ends.curie.unique()}
    hit = pd.Series([any(norm(w) in known[c] or norm(w).rstrip("s") in known[c] for w in ws.split("|")) for c, ws in zip(ends.curie, ends.words)], ends.index)
    gone = ends[~ends.mentioned]
    rows.append(dict(synonym_list=name, tagged_word_in_list=share(hit),
                     tagged_word_in_list_when_llm_says_absent=100 * (hit[gone.index] * gone.weight).sum() / gone.weight.sum()))
    ends["in_" + path] = hit
pd.DataFrame(rows).round(1).to_csv(f"{TAB}/tagged_words_summary.csv", index=False)
print(pd.DataFrame(rows).round(1).to_string(index=False))

gone = ends[~ends.mentioned].copy()
gone["tagged"] = gone.words.map(lambda w: sorted({norm(x) for x in w.split("|")}, key=len)[0])
gone["kg_name"] = gone.curie.map(label)
top = gone.groupby(["kg_name", "curie", "original", "tagged"]).agg(slots=("weight", "size"), in_babel_list=("in_curie_names_babel.tsv", "max")).reset_index()
top = top.sort_values("slots", ascending=False)
top.head(400).to_csv(f"{TAB}/tagged_words_not_mentioned.csv", index=False)
print(top.head(60).to_string(index=False, max_colwidth=38))
