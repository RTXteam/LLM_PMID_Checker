"""Count, over the whole KG, entity mappings that look wrong at the PubTator level.

The (concept, tagged word) list below was picked by hand from
results/tables/tagged_words_not_mentioned.csv (words behind "entity not mentioned" verdicts).
PubTator's current mention files (2026-11) are used; the KGX was built from the 2026-03 release.

Output: results/tables/pubtator_wrong_mappings.csv
"""
import os
import re

import duckdb
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PICKED = [  # concept id in PubTator, tagged word(s), what the word usually means
    ("NCBIGene:4513", "cox 2", "PTGS2 (cyclooxygenase-2)"), ("NCBIGene:112476", "pkc", "protein kinase C"),
    ("NCBIGene:6962", "tcr", "T-cell receptor"), ("NCBIGene:3700", "gp120", "HIV envelope protein gp120"),
    ("NCBIGene:22060", "p53", "Trp53 (not its pseudogene)"), ("NCBIGene:973", "iga", "immunoglobulin A"),
    ("NCBIGene:8836", "gh", "growth hormone"), ("NCBIGene:9768", "paf", "platelet-activating factor (a lipid)"),
    ("NCBIGene:79811", "met", "MET receptor"), ("NCBIGene:2069", "er", "estrogen receptor"), ("NCBIGene:163", "ace", "ACE"),
    ("NCBIGene:7294", "tyrosine kinase", "any tyrosine kinase"), ("MESH:C536897", "oedema", "edema"), ("MESH:C050366", "gan", "gallium nitride")]
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
con = duckdb.connect()
con.execute("SET threads=64; SET memory_limit='300GB'")
ids = ", ".join(f"'{c}'" for c, _, _ in PICKED)
used = con.execute(f"""SELECT substr(PMID, 6) AS pmid, o.original, o.curie, count(*) AS pairs, count(DISTINCT edge_id) AS edges FROM
      (SELECT PMID, edge_id, unnest([{{'original': original_subject, 'curie': subject_curie}}, {{'original': original_object, 'curie': object_curie}}]) AS o
       FROM '{ROOT}/data/pairs/pairs.parquet' WHERE original_subject IN ({ids}) OR original_object IN ({ids}))
    WHERE o.original IN ({ids}) GROUP BY ALL""").df()
con.register("used", used)
found = []
for kind in ("chemical", "disease", "gene"):
    prefix = "'NCBIGene:' || " if kind == "gene" else ""
    found.append(con.execute(f"""SELECT pmid, original, string_agg(words, '|') AS words FROM (
        SELECT pmid, {prefix}unnest(string_split(id, ';')) AS original, words
        FROM read_csv('{ROOT}/data/pubtator_mentions/{kind}2pubtator3.gz', delim='\\t', header=false, quote='', escape='', ignore_errors=true, auto_detect=false,
             columns={{'pmid':'VARCHAR','type':'VARCHAR','id':'VARCHAR','words':'VARCHAR','resource':'VARCHAR'}})
        WHERE pmid IN (SELECT pmid FROM used)) WHERE original IN ({ids}) GROUP BY ALL""").df())
m = used.merge(pd.concat(found), on=["pmid", "original"])
label = dict(con.execute(f"SELECT id, name FROM read_json('{ROOT}/data/nodes.jsonl', format='newline_delimited', columns={{id:'VARCHAR', name:'VARCHAR'}})").fetchall())
rows = []
for concept, word, meaning in PICKED:
    g = m[m.original == concept]
    tagged = g.words.map(lambda w: {norm(x) for x in w.split("|")})
    only = g[tagged.map(lambda t: word in t)]
    rows.append(dict(tagged_word=word, usually_means=meaning, mapped_to=label.get(g.curie.iloc[0], "") if len(g) else "", concept=concept,
                     pairs_with_this_word=int(only.pairs.sum()), all_pairs_of_concept=int(g.pairs.sum()),
                     share=100 * only.pairs.sum() / max(1, g.pairs.sum())))
df = pd.DataFrame(rows).sort_values("pairs_with_this_word", ascending=False).round(1)
df.to_csv(f"{ROOT}/results/tables/pubtator_wrong_mappings.csv", index=False)
print(df.to_string(index=False))
print("total pairs:", int(df.pairs_with_this_word.sum()))
