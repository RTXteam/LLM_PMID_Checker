"""Build the entity-synonym file given to LLM_PMID_Checker (--names_file).

LLM_PMID_Checker's default synonyms are the labels returned by the Node Normalizer. Those
lack everyday words: "neoplasm" does not list "cancer" or "tumor", NFKB1 does not list
"NF-kB", and the judge then answers "entity not mentioned". PubTator normalizes
to MeSH and NCBI Gene, so this adds the official MeSH entry terms and NCBI Gene symbols,
aliases and full names of every MeSH/Gene identifier that the KG itself lists as equivalent
to the node (nodes.jsonl: id + equivalent_identifiers).

Input : data/names/curie_all_names.tsv, data/nodes.jsonl, data/vocab/*
Output: data/names/curie_names_enriched.tsv    same format: curie_id, all_names (pipe-separated)
        data/names/curie_names_enriched_uncut.tsv   the same without the limit of 40 names per node
        results/tables/node_label_check.csv    nodes whose KG name is not a term of the original
                                               PubTator concept (most used first), for review
"""
import csv
import gzip
import json
import os

import duckdb
from lxml import etree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_NAMES = 40          # keeps prompts short; counts of truncated nodes are printed

equiv, label = {}, {}
with open(f"{ROOT}/data/nodes.jsonl") as fh:
    for line in fh:
        n = json.loads(line)
        ids = dict.fromkeys([n["id"]] + n.get("equivalent_identifiers", []))
        equiv[n["id"]] = [i for i in ids if i.startswith(("MESH:", "NCBIGene:"))]
        label[n["id"]] = n["name"]
os.makedirs(f"{ROOT}/results/tables", exist_ok=True)
needed = {i for ids in equiv.values() for i in ids}

terms = {}              # MESH:/NCBIGene: id -> list of names, preferred name first
for path, record, ui in [("desc2026.xml", "DescriptorRecord", "DescriptorUI"),
                         ("supp2026.xml", "SupplementalRecord", "SupplementalRecordUI")]:
    for _, rec in etree.iterparse(f"{ROOT}/data/vocab/{path}", tag=record, resolve_entities=False,
                                  no_network=True, load_dtd=False, huge_tree=True):
        key = "MESH:" + rec.findtext(ui)
        if key in needed:
            names = [rec.findtext(ui.replace("UI", "Name") + "/String")]
            names += [t.findtext("String") for t in rec.iterfind("ConceptList/Concept/TermList/Term")]
            terms[key] = [x for x in dict.fromkeys(names) if x]
        rec.clear()
        while rec.getprevious() is not None:
            del rec.getparent()[0]
with gzip.open(f"{ROOT}/data/vocab/gene_info.gz", "rt") as fh:
    col = {c.lstrip("#"): i for i, c in enumerate(next(fh).rstrip("\n").split("\t"))}
    for line in fh:
        f = line.rstrip("\n").split("\t")
        key = "NCBIGene:" + f[col["GeneID"]]
        if key in needed:
            names = [f[col["Symbol"]], f[col["Full_name_from_nomenclature_authority"]], f[col["description"]]]
            names += f[col["Synonyms"]].split("|")
            terms[key] = [x for x in dict.fromkeys(names) if x and x != "-"]
print(f"MeSH/Gene ids in KG nodes: {len(needed):,}; with terms found: {len(terms):,}")


def add(names, seen, new):
    """Append names not seen yet (case-insensitive); skip 'Neoplasms, Benign' if 'Benign Neoplasms' is there."""
    for x in new:
        x = x.replace("|", " ").strip()
        parts = x.lower().split(", ")
        if x.lower() in seen or (len(parts) == 2 and f"{parts[1]} {parts[0]}" in seen):
            continue
        seen.add(x.lower())
        names.append(x)


truncated = before = after = 0
with open(f"{ROOT}/data/names/curie_all_names.tsv") as src, \
     open(f"{ROOT}/data/names/curie_names_enriched.tsv", "w", newline="") as dst, \
     open(f"{ROOT}/data/names/curie_names_enriched_uncut.tsv", "w", newline="") as dst_uncut:
    w, w_uncut = csv.writer(dst, delimiter="\t"), csv.writer(dst_uncut, delimiter="\t")
    w.writerow(["curie_id", "all_names"])
    w_uncut.writerow(["curie_id", "all_names"])
    for row in csv.DictReader(src, delimiter="\t"):
        curie = row["curie_id"]
        names, seen = [], set()
        add(names, seen, [label.get(curie, "")] if label.get(curie) else [])
        add(names, seen, [x for x in row["all_names"].split("|") if x])
        before += len(names)
        # take turns between identifiers so that one long list cannot crowd out the others
        lists = [[t for t in terms.get(i, []) if ", " not in t] + [t for t in terms.get(i, []) if ", " in t]
                 for i in equiv.get(curie, [])]
        for k in range(max(map(len, lists), default=0)):
            add(names, seen, [l[k] for l in lists if k < len(l)])
        w_uncut.writerow([curie, "|".join(names)])
        truncated += len(names) > MAX_NAMES
        names = names[:MAX_NAMES]
        after += len(names)
        w.writerow([curie, "|".join(names)])
print(f"mean names per node: {before / len(label):.2f} -> {after / len(label):.2f}; nodes cut at {MAX_NAMES}: {truncated:,}")

# Nodes whose KG name is not among the terms of the concept PubTator actually tagged.
con = duckdb.connect()
con.execute("SET threads=32")
used = con.execute(f"""SELECT curie, original, count(*) AS pairs FROM (
      SELECT subject_curie AS curie, original_subject AS original FROM '{ROOT}/data/pairs/pairs.parquet' UNION ALL
      SELECT object_curie, original_object FROM '{ROOT}/data/pairs/pairs.parquet')
    GROUP BY ALL ORDER BY pairs DESC""").df()
used["kg_name"] = used.curie.map(label)
used["pubtator_concept"] = used.original.map(lambda i: terms.get(i, [""])[0])
same = [k.lower() in {t.lower() for t in terms.get(o, [])} for k, o in zip(used.kg_name, used.original)]
bad = used[[o in terms and not s for o, s in zip(used.original, same)]]
bad.head(5000).to_csv(f"{ROOT}/results/tables/node_label_check.csv", index=False)
print(bad.head(40).to_string(index=False, max_colwidth=45))
