"""Babel synonyms for the 221 labeled triples: Node Normalizer (to get the preferred CURIE), then Name Resolver.

Output: data/judge_check/curie_names_babel.tsv
"""
import csv
import json
import os
import urllib.request

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/data/judge_check"


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


rows = list(csv.DictReader(open(f"{D}/curie_all_names.tsv"), delimiter="\t"))
curies = [r["curie_id"] for r in rows]
norm = post("https://nodenormalization-sri.renci.org/get_normalized_nodes", {"curies": curies})
preferred = {c: (norm.get(c) or {}).get("id", {}).get("identifier", c) for c in curies}
babel = post("https://name-resolution-sri.renci.org/synonyms", {"preferred_curies": sorted(set(preferred.values()))})
added = 0
with open(f"{D}/curie_names_babel.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["curie_id", "all_names"])
    for r in rows:
        names = r["all_names"].split("|")
        seen = {n.lower() for n in names}
        for n in (babel.get(preferred[r["curie_id"]]) or {}).get("names", []):
            if n.lower() not in seen and len(names) < 100:
                seen.add(n.lower())
                names.append(n.replace("|", " "))
                added += 1
        w.writerow([r["curie_id"], "|".join(names)])
print(f"{len(rows)} entities, {added} names added")
