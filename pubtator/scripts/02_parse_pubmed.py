"""Extract title + abstract for every PMID cited in the PubTator KGX edges.

Input : data/edges.jsonl, data/pubmed_xml/{baseline,updatefiles}/*.xml.gz
Output: data/abstracts/parts/<file>.parquet   one per PubMed file (resumable)
        data/abstracts/abstracts.parquet      newest record per PMID
        data/abstracts/pmid_cache.db          SQLite cache in LLM_PMID_Checker's schema
        results/abstract_coverage.json        counts quoted in the report

Text is assembled exactly as LLM_PMID_Checker/src/pmid_extractor.py does it
("LABEL: text" sections joined by spaces), except that only the article's main
<Abstract> is used, not <OtherAbstract> (translations, plain-language summaries).
"""
import argparse
import glob
import gzip
import json
import os
import sqlite3
from multiprocessing import Pool

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lxml import etree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/data/abstracts"
PARTS = f"{OUT}/parts"
SCHEMA = pa.schema([("pmid", pa.int64()), ("version", pa.int32()), ("file", pa.string()),
                    ("deleted", pa.bool_()), ("title", pa.string()), ("abstract", pa.string())])
wanted = None  # sorted array of PMIDs, inherited by the worker processes


def is_wanted(pmid):
    i = np.searchsorted(wanted, pmid)
    return i < len(wanted) and wanted[i] == pmid


def text_of(elem):
    return "".join(elem.itertext()).strip() if elem is not None else ""


def read_article(elem, wanted_pmid=lambda pmid: True):
    """(pmid, version, title, abstract) of a <PubmedArticle>; title is None if the PMID is not wanted."""
    pmid_elem = elem.find("MedlineCitation/PMID")
    pmid, version = int(pmid_elem.text), int(pmid_elem.get("Version", "1"))
    if not wanted_pmid(pmid):
        return pmid, version, None, None
    article = elem.find("MedlineCitation/Article")
    sections = []
    for part in article.findall("Abstract/AbstractText"):
        text = text_of(part)
        if text:
            label = part.get("Label", "")
            sections.append(f"{label}: {text}" if label else text)
    return pmid, version, text_of(article.find("ArticleTitle")), " ".join(sections)


def parse_file(path):
    name = os.path.basename(path).replace(".xml.gz", "")
    out = f"{PARTS}/{name}.parquet"
    if os.path.exists(out):
        return 0
    rows = []
    with gzip.open(path, "rb") as fh:
        for _, elem in etree.iterparse(fh, tag=("PubmedArticle", "DeleteCitation"),
                                       resolve_entities=False, no_network=True, huge_tree=True):
            if elem.tag == "DeleteCitation":
                rows += [(int(p.text), 0, name, True, "", "") for p in elem.findall("PMID")
                         if is_wanted(int(p.text))]
            else:
                pmid, version, title, abstract = read_article(elem, is_wanted)
                if title is not None:
                    rows.append((pmid, version, name, False, title, abstract))
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]
    table = pa.Table.from_arrays([pa.array(c, t.type) for c, t in zip(zip(*rows), SCHEMA)],
                                 schema=SCHEMA) if rows else SCHEMA.empty_table()
    pq.write_table(table, out + ".tmp", compression="zstd")
    os.rename(out + ".tmp", out)
    return len(rows)


def main():
    global wanted
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=256)
    args = ap.parse_args()
    os.makedirs(PARTS, exist_ok=True)
    os.makedirs(f"{ROOT}/results", exist_ok=True)

    con = duckdb.connect()
    con.execute("SET threads=64; SET memory_limit='300GB'")
    con.execute(f"SET temp_directory='{ROOT}/.cache/tmp/duckdb'")
    con.execute(f"""CREATE TABLE cited AS SELECT DISTINCT substr(p, 6)::BIGINT AS pmid FROM (
                      SELECT unnest(publications) AS p FROM read_json('{ROOT}/data/edges.jsonl',
                      format='newline_delimited', columns={{publications:'VARCHAR[]'}}))""")
    wanted = np.sort(con.execute("SELECT pmid FROM cited").fetchnumpy()["pmid"])
    print(f"{len(wanted):,} distinct PMIDs cited by the KG", flush=True)

    files = sorted(glob.glob(f"{ROOT}/data/pubmed_xml/*/*.xml.gz"))
    files.sort(key=os.path.getsize, reverse=True)
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(parse_file, files), 1):
            if i % 200 == 0 or i == len(files):
                print(f"parsed {i}/{len(files)} PubMed files", flush=True)

    # Later files supersede earlier ones; within a file, the highest version wins.
    con.execute(f"""CREATE TABLE newest AS
        SELECT pmid, arg_max(struct_pack(file, deleted, title, abstract), (file, version)) AS r
        FROM read_parquet('{PARTS}/*.parquet') GROUP BY pmid""")
    con.execute(f"""COPY (SELECT c.pmid, r.file AS source_file, coalesce(r.deleted, false) AS deleted,
                          r.title AS title, r.abstract AS abstract, r IS NULL AS not_in_pubmed_files
                   FROM cited c LEFT JOIN newest USING (pmid) ORDER BY c.pmid)
                   TO '{OUT}/abstracts.parquet' (FORMAT parquet, COMPRESSION zstd)""")

    db = f"{OUT}/pmid_cache.db"
    if os.path.exists(db):
        os.remove(db)
    sq = sqlite3.connect(db)
    sq.execute("PRAGMA journal_mode=OFF")
    sq.execute("PRAGMA synchronous=OFF")
    sq.execute("""CREATE TABLE pmid_abstracts (pmid TEXT PRIMARY KEY, title TEXT NOT NULL,
                  abstract TEXT NOT NULL, fetch_date TEXT NOT NULL, error TEXT)""")
    cur = con.execute(f"""SELECT pmid::VARCHAR, coalesce(title, ''), coalesce(abstract, ''), source_file,
               CASE WHEN not_in_pubmed_files THEN 'PMID not found in PubMed bulk files'
                    WHEN deleted THEN 'PMID deleted from PubMed'
                    WHEN coalesce(abstract, '') = '' THEN 'No abstract available' END
        FROM '{OUT}/abstracts.parquet'""")
    while rows := cur.fetchmany(100_000):
        sq.executemany("INSERT INTO pmid_abstracts VALUES (?,?,?,coalesce(?, ''),?)", rows)
    sq.execute("CREATE INDEX idx_fetch_date ON pmid_abstracts(fetch_date)")
    sq.commit()
    sq.close()

    cov = con.execute(f"""SELECT count(*) AS cited_pmids,
          count(*) FILTER (not_in_pubmed_files) AS not_in_pubmed_files,
          count(*) FILTER (deleted) AS deleted_from_pubmed,
          count(*) FILTER (NOT deleted AND NOT not_in_pubmed_files AND abstract = '') AS title_only,
          count(*) FILTER (NOT deleted AND abstract != '') AS with_abstract,
          median(length(abstract)) FILTER (abstract != '') AS median_abstract_chars
        FROM '{OUT}/abstracts.parquet'""").df().iloc[0].to_dict()
    cov = {k: int(v) for k, v in cov.items()}
    cov["pubmed_files"] = len(files)
    with open(f"{ROOT}/results/abstract_coverage.json", "w") as fh:
        json.dump(cov, fh, indent=2)
    print(json.dumps(cov, indent=2))


if __name__ == "__main__":
    main()
