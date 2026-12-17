"""Build a third, larger synonym file from Translator Babel, served by the Name Resolver.

For every node CURIE the Name Resolver returns all names in its Babel clique (about 450 requests
of 500 CURIEs, 4 at a time). These are added after the names of curie_names_enriched.tsv.

Output: data/names/nameres_synonyms.jsonl      raw answers, {"curie", "names"}
        data/names/nameres_status.json         Babel / Name Resolver version used
        data/names/curie_names_babel.tsv       Node Normalizer + MeSH / NCBI Gene + Babel
        data/names/curie_names_all.tsv         the same without any length limit (used for the vote experiment)
        data/names/curie_names_babel_only.tsv  Node Normalizer + Babel (no separate MeSH / Gene files needed)
        results/tables/synonym_lists.csv       size of the three lists
"""
import asyncio
import csv
import json
import os
import re
import urllib.request

import aiohttp
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://name-resolution-sri.renci.org"
MAX_NAMES = 100
D = f"{ROOT}/data/names"
RAW = f"{D}/nameres_synonyms.jsonl"


async def fetch(session, gate, batch):
    async with gate:
        for attempt in range(5):
            try:
                async with session.post(f"{URL}/synonyms", json={"preferred_curies": batch},
                                        timeout=aiohttp.ClientTimeout(total=300)) as r:
                    r.raise_for_status()
                    return await r.json()
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                print(f"retry {attempt + 1}: {e!r}", flush=True)
                await asyncio.sleep(5 * (attempt + 1))
        raise RuntimeError("Name Resolver request failed five times")


async def download(curies):
    gate = asyncio.Semaphore(4)
    batches = [curies[i:i + 500] for i in range(0, len(curies), 500)]
    async with aiohttp.ClientSession() as session:
        with open(RAW + ".tmp", "w") as out:
            for i, job in enumerate(asyncio.as_completed([fetch(session, gate, b) for b in batches]), 1):
                for curie, rec in (await job).items():
                    out.write(json.dumps({"curie": curie, "names": (rec or {}).get("names", [])}) + "\n")
                if i % 50 == 0 or i == len(batches):
                    print(f"{i}/{len(batches)} batches", flush=True)
    os.rename(RAW + ".tmp", RAW)


def key(name):
    """Ignore case, punctuation and tags such as '(disorder)' or ', NOS' when removing duplicates."""
    name = re.sub(r"\((disorder|finding|diagnosis|substance|medication|product|qualifier value)\)|,? NOS$", "", name)
    return re.sub(r"[^a-z0-9+]", "", name.lower())


def main():
    current = pd.read_csv(f"{D}/curie_names_enriched.tsv", sep="\t", keep_default_na=False, quoting=csv.QUOTE_MINIMAL)
    if not os.path.exists(RAW):
        asyncio.run(download(current.curie_id.tolist()))
        with urllib.request.urlopen(f"{URL}/status") as r, open(f"{D}/nameres_status.json", "wb") as out:
            out.write(r.read())
    babel = {}
    with open(RAW) as fh:
        for line in fh:
            rec = json.loads(line)
            babel[rec["curie"]] = rec["names"]
    basic = pd.read_csv(f"{D}/curie_all_names.tsv", sep="\t", keep_default_na=False)

    def add_babel(table, limit=MAX_NAMES):
        merged, truncated = [], 0
        for curie, names in zip(table.curie_id, table.all_names):
            names = [n for n in names.split("|") if n]
            seen = {key(n) for n in names}
            for n in babel.get(curie, []):
                n = n.replace("|", " ").replace("\t", " ").strip()
                if key(n) and key(n) not in seen:
                    seen.add(key(n))
                    names.append(n)
            truncated += len(names) > limit
            merged.append("|".join(names[:limit]))
        return merged, truncated

    merged, truncated = add_babel(current)
    current.assign(all_names=merged).to_csv(f"{D}/curie_names_babel.tsv", sep="\t", index=False)
    uncut = pd.read_csv(f"{D}/curie_names_enriched_uncut.tsv", sep="\t", keep_default_na=False)
    everything, _ = add_babel(uncut, limit=10**6)
    uncut.assign(all_names=everything).to_csv(f"{D}/curie_names_all.tsv", sep="\t", index=False)
    only, _ = add_babel(basic)
    basic.assign(all_names=only).to_csv(f"{D}/curie_names_babel_only.tsv", sep="\t", index=False)

    rows = []
    for label, names in [("Node Normalizer labels", basic.all_names), ("+ MeSH / NCBI Gene", current.all_names),
                         ("Node Normalizer + Babel only", pd.Series(only)), ("+ MeSH / NCBI Gene + Babel", pd.Series(merged)),
                         ("+ MeSH / NCBI Gene + Babel, no length limit", pd.Series(everything))]:
        n = names.map(lambda s: len([x for x in s.split("|") if x]))
        rows.append(dict(synonym_list=label, mean_names=n.mean(), median_names=n.median(), p99_names=n.quantile(0.99), max_names=n.max(),
                         nodes_with_one_name_or_none=(n <= 1).sum()))
    pd.DataFrame(rows).round(2).to_csv(f"{ROOT}/results/tables/synonym_lists.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(f"nodes unknown to the Name Resolver: {sum(not babel.get(c) for c in current.curie_id):,} of {len(current):,}; "
          f"nodes cut at {MAX_NAMES}: {truncated:,}")


if __name__ == "__main__":
    main()
