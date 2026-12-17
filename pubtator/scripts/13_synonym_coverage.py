"""LLM-free check of the synonym lists: does any listed name literally occur in title + abstract?

PubTator tagged both entities of every pair in the title/abstract, so with a perfect name list (and
perfect tagging) this would be near 100 percent. Matching ignores case and punctuation and needs
whole words; a trailing plural "s" is allowed; one-character names are ignored.

Uses the "pairs" sample and the LLM's subject_mentioned / object_mentioned flags of the main run.
Output: results/tables/synonym_coverage.csv         coverage per list, weighted to the whole KG
        results/tables/synonym_coverage_vs_llm.csv  literal match vs the LLM's "mentioned" flag
        results/tables/synonym_limit.csv            does allowing more names per node find more entities?
        results/tables/entities_still_missing.csv   nodes most often flagged as not mentioned
"""
import csv
import glob
import os
import re
import sqlite3

import duckdb
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = f"{ROOT}/results/tables"
KEY = ["subject_curie", "predicate", "object_curie", "PMID"]
LISTS = {"Node Normalizer labels": "curie_all_names.tsv", "+ MeSH / NCBI Gene": "curie_names_enriched.tsv",
         "Node Normalizer + Babel only": "curie_names_babel_only.tsv", "+ MeSH / NCBI Gene + Babel": "curie_names_babel.tsv"}

norm = lambda s: " " + re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() + " "
con = duckdb.connect()
pairs = con.sql(f"""SELECT p.subject_curie, p.predicate, p.object_curie, p.PMID, p.original_subject, p.original_object,
    a.title || ' . ' || a.abstract AS text FROM '{ROOT}/data/samples/pairs.parquet' p
    JOIN '{ROOT}/data/abstracts/abstracts.parquet' a ON substr(p.PMID, 6)::BIGINT = a.pmid""").df()
llm = pd.concat([pd.read_sql("SELECT subject_curie, predicate, object_curie, PMID, support, subject_mentioned, object_mentioned FROM evaluations",
                             sqlite3.connect(f)) for f in glob.glob(f"{ROOT}/results/judgments/main_120b/shard*.db")])
pairs = pairs.merge(llm, on=KEY)
pairs["text"] = pairs.text.map(norm)
pop = pd.read_csv(f"{ROOT}/results/population.csv").set_index("predicate").pairs_with_abstract
weight = pairs.predicate.map(pop) / pairs.predicate.map(pairs.predicate.value_counts())

label = dict(con.sql(f"SELECT id, name FROM read_json('{ROOT}/data/nodes.jsonl', format='newline_delimited', columns={{id:'VARCHAR', name:'VARCHAR'}})").fetchall())
ends = pd.concat([pd.DataFrame(dict(curie=pairs[f"{e}_curie"], original=pairs[f"original_{e}"], text=pairs.text, weight=weight,
                                    llm_mentioned=pairs[f"{e}_mentioned"].str.lower() == "true")) for e in ("subject", "object")])
rows = []
for name, path in LISTS.items():
    t = pd.read_csv(f"{ROOT}/data/names/{path}", sep="\t", keep_default_na=False, quoting=csv.QUOTE_MINIMAL)
    needed = set(ends.curie)
    terms = {c: {x for x in {norm(n) for n in [label[c]] + a.split("|")} if len(x) > 3}
             for c, a in zip(t.curie_id, t.all_names) if c in needed}
    ends[name] = [any(x in text or x[:-1] + "s " in text for x in terms[c]) for c, text in zip(ends.curie, ends.text)]
    n = len(pairs)
    hit_both = ends[name].values[:n] & ends[name].values[n:]
    rows.append(dict(synonym_list=name, entity_found_literally=100 * (ends[name] * ends.weight).sum() / ends.weight.sum(),
                     both_entities_found=100 * (hit_both * weight).sum() / weight.sum()))
pd.DataFrame(rows).round(1).to_csv(f"{TAB}/synonym_coverage.csv", index=False)
print(pd.DataFrame(rows).round(1).to_string(index=False))

last = list(LISTS)[-1]
rows = []
for flag in (True, False):
    g = ends[ends.llm_mentioned == flag]
    rows.append(dict(llm_says="mentioned" if flag else "not mentioned", entity_slots=len(g), weighted_share=100 * g.weight.sum() / ends.weight.sum(),
                     **{f"literal match: {k}": 100 * (g[k] * g.weight).sum() / g.weight.sum() for k in LISTS}))
pd.DataFrame(rows).round(1).to_csv(f"{TAB}/synonym_coverage_vs_llm.csv", index=False)
print(pd.DataFrame(rows).round(1).T.to_string())

miss = ends.assign(missing=~ends.llm_mentioned).groupby(["curie", "original"]).agg(
    slots=("missing", "size"), not_mentioned=("missing", "sum")).reset_index()
lit = ends[~ends.llm_mentioned].groupby(["curie", "original"])[last].sum().rename("of_those_babel_name_in_text")
miss = miss.merge(lit, on=["curie", "original"])
miss.insert(1, "kg_name", miss.curie.map(label))
miss.sort_values("not_mentioned", ascending=False).head(60).to_csv(f"{TAB}/entities_still_missing.csv", index=False)
print(miss.sort_values("not_mentioned", ascending=False).head(25).to_string(index=False, max_colwidth=40))

# Is a limit on names per node harmful? Position in the uncut list of the first name found in the text.
t = pd.read_csv(f"{ROOT}/data/names/curie_names_all.tsv", sep="\t", keep_default_na=False)
needed = set(ends.curie)
terms = {c: [norm(n) for n in a.split("|")] for c, a in zip(t.curie_id, t.all_names) if c in needed}
position = [next((i for i, x in enumerate(terms[c]) if len(x) > 3 and (x in text or x[:-1] + "s " in text)), 10**9) for c, text in zip(ends.curie, ends.text)]
first, last, length = np.array(position[:len(pairs)]), np.array(position[len(pairs):]), ends.curie.map(lambda c: len(terms[c])).to_numpy()
rows = []
for limit in (40, 100, 200, 500, 10**9):
    n = np.minimum(length[:len(pairs)], limit) + np.minimum(length[len(pairs):], limit)
    rows.append(dict(names_per_node_at_most=limit if limit < 10**9 else "no limit", both_entities_found=100 * (((first < limit) & (last < limit)) * weight).sum() / weight.sum(),
                     mean_names_in_prompt=n.mean(), most_names_in_prompt=n.max()))
pd.DataFrame(rows).round(2).to_csv(f"{TAB}/synonym_limit.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string(index=False))
