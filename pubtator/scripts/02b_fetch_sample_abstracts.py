"""Fetch title + abstract of the sampled PMIDs from PubMed (E-utilities), for re-running the LLM without the PubMed bulk files.

  python -I scripts/02b_fetch_sample_abstracts.py [--what compare|pairs|all] [--limit N]

compare: the 7,000 pairs judged by every model (default); pairs: the 67,344 pairs of the main sample; all: also the edge sample.
An NCBI API key in NCBI_key.txt is optional; without it NCBI allows 3 requests per second, and this script stays below that.
PubMed records change: every text is compared with the checksum of the text that was judged (sample/abstracts.parquet)
and the number of changed or missing records is printed.

Output: data/samples/pmid_cache_pairs.db    abstract cache in LLM_PMID_Checker's schema (PMIDs already there are skipped)
"""
import argparse
import hashlib
import importlib.util
import os
import sqlite3
import time
import urllib.parse
import urllib.request

import duckdb
from lxml import etree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("parse_pubmed", f"{ROOT}/scripts/02_parse_pubmed.py")
parse_pubmed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parse_pubmed)            # same text assembly as for the bulk files

ap = argparse.ArgumentParser()
ap.add_argument("--what", choices=["compare", "pairs", "all"], default="compare")
ap.add_argument("--limit", type=int)
ap.add_argument("--db", default=f"{ROOT}/data/samples/pmid_cache_pairs.db")
args = ap.parse_args()
where = {"compare": "in_compare", "pairs": "in_pairs", "all": "true"}[args.what]
pmids = [r[0] for r in duckdb.sql(f"SELECT DISTINCT substr(PMID, 6) FROM '{ROOT}/sample/pairs.parquet' WHERE {where} ORDER BY 1").fetchall()][:args.limit]
expected = dict(duckdb.sql(f"SELECT pmid, sha256_first8 FROM '{ROOT}/sample/abstracts.parquet'").fetchall())
key = open(f"{ROOT}/NCBI_key.txt").read().strip() if os.path.exists(f"{ROOT}/NCBI_key.txt") else None

os.makedirs(os.path.dirname(args.db), exist_ok=True)
db = sqlite3.connect(args.db)
db.execute("CREATE TABLE IF NOT EXISTS pmid_abstracts (pmid TEXT PRIMARY KEY, title TEXT NOT NULL, abstract TEXT NOT NULL, fetch_date TEXT NOT NULL, error TEXT)")
db.execute("CREATE INDEX IF NOT EXISTS idx_fetch_date ON pmid_abstracts(fetch_date)")
have = {r[0] for r in db.execute("SELECT pmid FROM pmid_abstracts")}
todo = [p for p in pmids if p not in have]
print(f"{len(pmids):,} PMIDs, {len(todo):,} to fetch", flush=True)
same = changed = 0
for i in range(0, len(todo), 200):
    form = {"db": "pubmed", "id": ",".join(todo[i:i + 200]), "retmode": "xml", "tool": "llm_pmid_checker"}
    if key:
        form["api_key"] = key
    for attempt in range(5):
        try:
            with urllib.request.urlopen("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", urllib.parse.urlencode(form).encode(), timeout=120) as r:
                root = etree.fromstring(r.read(), etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True))
            break
        except Exception as e:                   # transient server errors are common; give up after five tries
            print(f"retry {attempt + 1}: {type(e).__name__}", flush=True)
            time.sleep(5 * (attempt + 1))
    else:
        raise SystemExit("PubMed did not answer; run again to continue")
    rows = []
    for article in root.iter("PubmedArticle"):
        pmid, _, title, abstract = parse_pubmed.read_article(article)
        rows.append((str(pmid), title, abstract, time.strftime("%Y-%m-%d"), None if abstract else "No abstract available"))
        ok = hashlib.sha256(f"{title}\n{abstract}".encode()).digest()[:8] == bytes(expected.get(pmid, b""))
        same, changed = same + ok, changed + (not ok)
    db.executemany("INSERT OR REPLACE INTO pmid_abstracts VALUES (?,?,?,?,?)", rows)
    db.commit()
    time.sleep(0.4)
print(f"fetched {same + changed:,}: {same:,} identical to the judged text, {changed:,} changed since; {len(todo) - same - changed:,} not returned by PubMed")
