"""Measure judge throughput on real PubTator (edge, PMID) pairs.

  python scripts/07_scaling_test.py --model gpt-oss-120b --concurrency 64 128 256 512 --rows 3000

Draws a fixed random set of pairs with an abstract (seeded), sends a short unrecorded
warm-up, then runs LLM_PMID_Checker once per concurrency level on fresh rows (so prefix
caching cannot flatter later levels). Appends to results/scaling_test.csv. The rate is
(rows / wall time) as reported by main.py itself, which excludes start-up.
"""
import argparse
import csv
import os
import re
import subprocess

import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--concurrency", type=int, nargs="+", required=True)
ap.add_argument("--rows", type=int, default=3000)
ap.add_argument("--note", default="")
args = ap.parse_args()

work = f"{ROOT}/data/scaling"
os.makedirs(work, exist_ok=True)
con = duckdb.connect()
con.execute("SET threads=32")
con.execute(f"""CREATE TABLE s AS SELECT *, row_number() OVER (ORDER BY hash(edge_id || PMID || '{args.model}')) AS r
                FROM (SELECT * FROM '{ROOT}/data/pairs/pairs.parquet' WHERE has_abstract
                      AND hash(edge_id || PMID) % 500 = 0)""")
out_csv = f"{ROOT}/results/scaling_test.csv"
new = not os.path.exists(out_csv)
start = 1
for i, conc in enumerate([args.concurrency[0]] + args.concurrency):
    n = 500 if i == 0 else args.rows          # i == 0 is the warm-up
    tag = f"{args.model}_c{conc}" + ("_warmup" if i == 0 else "")
    con.execute(f"COPY (SELECT * EXCLUDE r FROM s WHERE r BETWEEN {start} AND {start + n - 1}) "
                f"TO '{work}/{tag}.parquet' (FORMAT parquet)")
    start += n
    log = f"{ROOT}/logs/scaling_{tag}.log"
    with open(log, "w") as fh:
        subprocess.run(["bash", f"{ROOT}/scripts/run_checker.sh", "--input", f"{work}/{tag}.parquet",
                        "--output", f"{work}/{tag}.db", "--val_model", f"{args.model}-vllm",
                        "--pmid_cache", f"{ROOT}/data/abstracts/pmid_cache.db",
                        "--node_dict", f"{ROOT}/data/nodes.jsonl",
                        "--names_file", f"{ROOT}/data/names/curie_all_names.tsv",
                        "--include_title", "--max_concurrent", str(conc), "--overwrite"],
                       stdout=fh, stderr=subprocess.STDOUT, check=True)
    if i == 0:
        continue
    text = open(log, errors="replace").read()
    rows, secs = re.search(r"Newly evaluated: ([\d,]+) rows in ([\d.]+)s", text).groups()
    rows, secs = int(rows.replace(",", "")), float(secs)
    tok = [tuple(map(int, m)) for m in re.findall(r"prompt=(\d+), completion=(\d+)", text)]
    rec = dict(model=args.model, concurrency=conc, rows=rows, seconds=secs, rows_per_s=round(rows / secs, 2),
               mean_prompt_tokens=round(sum(t[0] for t in tok) / len(tok)),
               mean_completion_tokens=round(sum(t[1] for t in tok) / len(tok)), note=args.note)
    with open(out_csv, "a", newline="") as fh:
        w = csv.DictWriter(fh, rec.keys())
        if new:
            w.writeheader()
            new = False
        w.writerow(rec)
    print(rec, flush=True)
