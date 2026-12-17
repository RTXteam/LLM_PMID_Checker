"""Turn the LLM judgments into the tables and numbers quoted in REPORT.md.

Estimates are weighted back to the whole graph: each predicate was sampled separately, so a
predicate's result counts in proportion to its number of (edge, PMID) pairs, or of edges, in the
full KG. Rows where the LLM gave no usable verdict ("error") are counted and left out.

Output: results/tables/*.csv and results/numbers.json
"""
import glob
import json
import os
import re
import sqlite3
import subprocess
import sys

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = f"{ROOT}/results/tables"
os.makedirs(TAB, exist_ok=True)
KEY = ["subject_curie", "predicate", "object_curie", "PMID"]
numbers = {}


def load_run(run):
    frames = [pd.read_sql("SELECT * FROM evaluations", sqlite3.connect(f))
              for f in sorted(glob.glob(f"{ROOT}/results/judgments/{run}/shard*.db"))]
    df = pd.concat(frames, ignore_index=True)
    assert not df.duplicated(KEY).any(), f"duplicate rows in {run}"
    for c in ("subject_mentioned", "object_mentioned"):
        df[c] = df[c].str.lower() == "true"
    return df


def weighted_share(df, y, N, domain=None, clip=True):
    """Share of rows with y true, within `domain`, for the whole KG, with 95% CI.

    Stratified ratio estimator: each row of predicate h stands for N[h]/n[h] rows of the KG.
    The variance is the usual linearized one with finite-population correction.
    """
    d = pd.Series(1.0, df.index) if domain is None else domain.astype(float)
    y = y.astype(float) * d
    n = df.groupby("predicate").size()
    w = df.predicate.map(N) / df.predicate.map(n)
    share = (w * y).sum() / (w * d).sum()
    resid = (y - share * d) / (w * d).sum()
    var = sum(N[h] ** 2 * (1 - n[h] / N[h]) / n[h] * resid[df.predicate == h].var(ddof=1) for h in n.index)
    half = 1.96 * np.sqrt(var)
    lo, hi = (max(0, share - half), min(1, share + half)) if clip else (share - half, share + half)
    return dict(pct=100 * share, lo=100 * lo, hi=100 * hi, n=int(d.sum()))


def wilson(k, n):
    """95% Wilson interval for k successes out of n, in percent."""
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * (mid - half), 100 * (mid + half)


# ---------------------------------------------------------------- inputs
con = duckdb.connect()
pop = pd.read_csv(f"{ROOT}/results/population.csv").set_index("predicate")
N_PAIRS = pop.drop("ALL").pairs_with_abstract.to_dict()
N_EDGES = pop.drop("ALL").edges_with_abstract.to_dict()
PREDICATES = list(N_PAIRS)
judged = load_run("main_120b")
numbers["rows_judged"] = len(judged)
numbers["rows_error"] = int((judged.support == "error").sum())
ok = judged[judged.support != "error"]
cols = KEY + ["subject_name", "object_name", "support", "subject_mentioned", "object_mentioned"]
pairs = con.sql(f"SELECT subject_curie, predicate, object_curie, PMID, edge_id FROM '{ROOT}/data/samples/pairs.parquet'").df()
pairs = pairs.merge(ok[cols], on=KEY)
edges = con.sql(f"SELECT subject_curie, predicate, object_curie, PMID, edge_id, n_pmids, n_abstracts FROM '{ROOT}/data/samples/edges.parquet'").df()
edges = edges.merge(ok[cols], on=KEY)

# ---------------------------------------------------------------- 1. (edge, PMID) pairs
rows = []
for h in PREDICATES:
    g = pairs[pairs.predicate == h]
    r = dict(predicate=h, kg_pairs=N_PAIRS[h], judged=len(g))
    for s in ("yes", "maybe", "no"):
        r[s], r[f"{s}_lo"], r[f"{s}_hi"] = wilson((g.support == s).sum(), len(g))
    rows.append(r)
r = dict(predicate="ALL (weighted)", kg_pairs=sum(N_PAIRS.values()), judged=len(pairs))
for s in ("yes", "maybe", "no"):
    e = weighted_share(pairs, pairs.support == s, N_PAIRS)
    r[s], r[f"{s}_lo"], r[f"{s}_hi"] = e["pct"], e["lo"], e["hi"]
rows.append(r)
pd.DataFrame(rows).round(2).to_csv(f"{TAB}/pair_support_by_predicate.csv", index=False)
numbers["pair_support"] = rows

# ---------------------------------------------------------------- 2. edges
e = edges.groupby(["edge_id", "predicate"]).agg(
    judged=("support", "size"), n_abstracts=("n_abstracts", "first"), n_pmids=("n_pmids", "first"),
    any_yes=("support", lambda s: (s == "yes").any()),
    any_yes_maybe=("support", lambda s: s.isin(["yes", "maybe"]).any()),
    share_yes=("support", lambda s: (s == "yes").mean())).reset_index()
rows = []
for h in PREDICATES:
    g = e[e.predicate == h]
    r = dict(predicate=h, kg_edges=N_EDGES[h], edges_judged=len(g), abstracts_judged=int(g.judged.sum()),
             edges_over_cap=int((g.n_abstracts > 25).sum()))
    r["any_yes"], r["any_yes_lo"], r["any_yes_hi"] = wilson(g.any_yes.sum(), len(g))
    r["any_yes_or_maybe"], _, _ = wilson(g.any_yes_maybe.sum(), len(g))
    rows.append(r)
a, b = weighted_share(e, e.any_yes, N_EDGES), weighted_share(e, e.any_yes_maybe, N_EDGES)
rows.append(dict(predicate="ALL (weighted)", kg_edges=sum(N_EDGES.values()), edges_judged=len(e),
                 abstracts_judged=int(e.judged.sum()), edges_over_cap=int((e.n_abstracts > 25).sum()),
                 any_yes=a["pct"], any_yes_lo=a["lo"], any_yes_hi=a["hi"], any_yes_or_maybe=b["pct"]))
pd.DataFrame(rows).round(2).to_csv(f"{TAB}/edge_support_by_predicate.csv", index=False)
numbers["edge_support"] = rows

rows = []
for label, lo, hi in [("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-25", 6, 25), (">25", 26, 10**9)]:
    d = e.n_abstracts.between(lo, hi)
    r = weighted_share(e, e.any_yes, N_EDGES, d)
    rows.append(dict(abstracts_per_edge=label, edges_judged=r["n"],
                     share_of_kg_edges=weighted_share(e, d, N_EDGES)["pct"],
                     any_yes=r["pct"], any_yes_lo=r["lo"], any_yes_hi=r["hi"]))
pd.DataFrame(rows).round(2).to_csv(f"{TAB}/edge_support_by_n_abstracts.csv", index=False)
numbers["edge_support_by_n_abstracts"] = rows

# ---------------------------------------------------------------- 3. why pairs fail: entity mentions
both = pairs.subject_mentioned & pairs.object_mentioned
mention = {"both mentioned": both, "subject only": pairs.subject_mentioned & ~pairs.object_mentioned,
           "object only": ~pairs.subject_mentioned & pairs.object_mentioned,
           "neither": ~pairs.subject_mentioned & ~pairs.object_mentioned}
rows = []
for label, m in mention.items():
    rows.append(dict(mention=label, all_pairs=weighted_share(pairs, m, N_PAIRS)["pct"],
                     among_no=weighted_share(pairs, m, N_PAIRS, pairs.support == "no")["pct"],
                     yes_within=weighted_share(pairs, pairs.support == "yes", N_PAIRS, m)["pct"]))
pd.DataFrame(rows).round(2).to_csv(f"{TAB}/entity_mentions.csv", index=False)
numbers["entity_mentions"] = rows
rows = []
for h in PREDICATES:
    g = pairs[pairs.predicate == h]
    b = g.subject_mentioned & g.object_mentioned
    rows.append(dict(predicate=h, both_mentioned=100 * b.mean(), yes_if_both_mentioned=100 * (g[b].support == "yes").mean(),
                     no_with_both_mentioned=100 * ((g.support == "no") & b).mean(),
                     no_with_entity_missing=100 * ((g.support == "no") & ~b).mean()))
pd.DataFrame(rows).round(2).to_csv(f"{TAB}/mentions_by_predicate.csv", index=False)
numbers["mentions_by_predicate"] = rows

# ---------------------------------------------------------------- 4. by type of entity pair
cats = con.sql(f"SELECT id, category FROM read_json('{ROOT}/data/nodes.jsonl', format='newline_delimited', "
               "columns={id:'VARCHAR', category:'VARCHAR[]'})").df()


def simple_type(c):
    c = set(c)
    if c & {"biolink:Gene", "biolink:Protein"}:
        return "gene"
    if "biolink:DiseaseOrPhenotypicFeature" in c:
        return "disease"
    return "chemical" if "biolink:ChemicalEntity" in c else "other"


kind = dict(zip(cats.id, cats.category.map(simple_type)))
pairs["types"] = [" - ".join(sorted((kind[s], kind[o]))) for s, o in zip(pairs.subject_curie, pairs.object_curie)]
rows = []
for t, g in pairs.groupby("types"):
    if len(g) >= 100:
        r = weighted_share(pairs, pairs.support == "yes", N_PAIRS, pairs.types == t)
        rows.append(dict(entity_types=t, judged=r["n"], share_of_kg_pairs=weighted_share(pairs, pairs.types == t, N_PAIRS)["pct"],
                         yes=r["pct"], yes_lo=r["lo"], yes_hi=r["hi"]))
pd.DataFrame(rows).round(2).to_csv(f"{TAB}/pair_support_by_entity_types.csv", index=False)
numbers["pair_support_by_entity_types"] = rows

# ---------------------------------------------------------------- 5. effect of the title, and 20b vs 120b
numbers["comparisons"] = []
for run, label in [("upstream_120b", "120b as shipped: abstract only, Node Normalizer synonyms"),
                   ("title_120b", "120b: + title"),
                   ("title_syn_20b", "20b: + title + MeSH/Gene synonyms (same input as main run)")]:
    if not glob.glob(f"{ROOT}/results/judgments/{run}/shard*.db"):
        continue
    other = load_run(run)
    m = ok[KEY + ["support"]].merge(other[other.support != "error"][KEY + ["support"]], on=KEY, suffixes=("_main", "_other"))
    pd.crosstab(m.support_main, m.support_other).to_csv(f"{TAB}/{run}_vs_main.csv")
    numbers["comparisons"].append(dict(
        run=label, rows=len(m), agreement_pct=100 * (m.support_main == m.support_other).mean(),
        kappa=cohen_kappa_score(m.support_main, m.support_other),
        weighted_yes_main=weighted_share(m, m.support_main == "yes", N_PAIRS),
        weighted_yes_other=weighted_share(m, m.support_other == "yes", N_PAIRS)))

# ---------------------------------------------------------------- 6. judge vs the labeled triples shipped with LLM_PMID_Checker
rows = []
for f in sorted(glob.glob(f"{ROOT}/results/judge_check/*.db")):
    d = pd.read_sql("SELECT ground_truth, support FROM evaluations", sqlite3.connect(f))
    t, y = d.ground_truth.str.lower() == "true", d.support == "yes"
    rows.append(dict(run=os.path.basename(f)[:-3], n=len(d), accuracy=100 * (t == y).mean(), precision=100 * t[y].mean(),
                     recall=100 * y[t].mean(), specificity=100 * (~y[~t]).mean()))
pd.DataFrame(rows).round(1).to_csv(f"{TAB}/judge_check.csv", index=False)
numbers["judge_check"] = rows

# ---------------------------------------------------------------- 7. synonym lists, on the same 7,000 pairs
def have(run):
    return bool(glob.glob(f"{ROOT}/results/judgments/{run}/shard*.db"))


compare = con.sql(f"SELECT subject_curie, predicate, object_curie, PMID FROM '{ROOT}/data/samples/compare.parquet'").df()
base = compare.merge(judged, on=KEY)
configs = [("120b", "abstract", "Node Normalizer (as shipped)", "upstream_120b", None),
           ("120b", "title + abstract", "Node Normalizer", "title_120b", "control_basic"),
           ("120b", "title + abstract", "+ MeSH / NCBI Gene (main run)", "main_120b", "control_enriched"),
           ("120b", "title + abstract", "+ MeSH / NCBI Gene (repeat of main run)", "repeat_120b", None),
           ("120b", "title + abstract", "Node Normalizer + Babel only", "babel_only_120b", None),
           ("120b", "title + abstract", "+ MeSH / NCBI Gene + Babel", "babel_120b", "control_babel"),
           ("120b", "title + abstract", "+ MeSH / NCBI Gene + PubTator's tagged words", "mentions_120b", None),
           ("120b", "title + abstract", "+ MeSH / NCBI Gene; PubTator's relation definitions", "pubtator_defs_120b", None),
           ("20b", "title + abstract", "+ MeSH / NCBI Gene", "title_syn_20b", None)]
rows, changes = [], []
runs = {}
for model, text, syn, run, control in configs:
    if not have(run):
        continue
    d = base if run == "main_120b" else load_run(run)
    d = d[d.support != "error"].reset_index(drop=True)
    runs[run] = d
    r = dict(model=model, text=text, synonyms=syn, rows=len(d),
             both_mentioned=weighted_share(d, d.subject_mentioned & d.object_mentioned, N_PAIRS)["pct"])
    for v in ("yes", "maybe", "no"):
        w = weighted_share(d, d.support == v, N_PAIRS)
        r[v] = w["pct"]
        if v == "yes":
            r["yes_lo"], r["yes_hi"] = w["lo"], w["hi"]
    if control and have(control):
        c = load_run(control)
        c = c[c.support != "error"]
        r.update(wrong_triples=len(c), wrong_triples_yes=100 * (c.support == "yes").mean(),
                 wrong_triples_yes_or_maybe=100 * c.support.isin(["yes", "maybe"]).mean())
    rows.append(r)
pd.DataFrame(rows).round(2).to_csv(f"{TAB}/synonym_ladder.csv", index=False)
numbers["synonym_ladder"] = rows
for a, b, label in [("upstream_120b", "title_120b", "add the title"), ("title_120b", "main_120b", "add MeSH / NCBI Gene synonyms"),
                    ("title_120b", "babel_only_120b", "add Babel synonyms instead"),
                    ("main_120b", "babel_120b", "add Babel on top of MeSH / NCBI Gene"),
                    ("main_120b", "mentions_120b", "add the exact words PubTator tagged"),
                    ("main_120b", "pubtator_defs_120b", "use PubTator's relation definitions"),
                    ("main_120b", "repeat_120b", "nothing (repeat run)"), ("main_120b", "title_syn_20b", "use the 20b model")]:
    if a in runs and b in runs:
        m = runs[a][KEY + ["support"]].merge(runs[b][KEY + ["support"]], on=KEY, suffixes=("_a", "_b"))
        ya, yb = m.support_a == "yes", m.support_b == "yes"
        diff = weighted_share(m, yb.astype(int) - ya.astype(int), N_PAIRS, clip=False)
        changes.append(dict(change=label, pairs=len(m), verdicts_changed=100 * (m.support_a != m.support_b).mean(),
                            became_yes=int((yb & ~ya).sum()), stopped_being_yes=int((ya & ~yb).sum()),
                            yes_change_points=diff["pct"], lo=diff["lo"], hi=diff["hi"]))
pd.DataFrame(changes).round(2).to_csv(f"{TAB}/synonym_changes.csv", index=False)
by = pd.DataFrame({run: d.groupby("predicate").support.apply(lambda v: 100 * (v == "yes").mean()) for run, d in runs.items()})
by.round(1).to_csv(f"{TAB}/yes_by_predicate_and_config.csv")
numbers["synonym_changes"] = changes

# ---------------------------------------------------------------- 9. run times, and what judging the whole KG would take
rows = []
for d in sorted(glob.glob(f"{ROOT}/logs/judgments/*")):
    done = [re.findall(r"Newly evaluated: ([\d,]+) rows in ([\d.]+)s", open(f, errors="replace").read()) for f in glob.glob(f"{d}/shard*.log")]
    if done and all(done):
        rate = sum(int(x[-1][0].replace(",", "")) / float(x[-1][1]) for x in done)      # GPUs work side by side
        rows.append(dict(run=os.path.basename(d), gpus=len(done), rows=sum(int(x[-1][0].replace(",", "")) for x in done),
                         rows_per_s_per_gpu=rate / len(done), days_for_whole_kg_on_2_gpus=sum(N_PAIRS.values()) / (2 * rate / len(done)) / 86400))
if rows:                              # the logs are not kept in git
    pd.DataFrame(rows).round(2).to_csv(f"{TAB}/run_times.csv", index=False)
numbers["run_times"] = rows

with open(f"{ROOT}/results/numbers.json", "w") as fh:
    json.dump(numbers, fh, indent=2, default=float)
for f in sorted(glob.glob(f"{TAB}/*.csv")):
    if os.path.basename(f) in ("human_grades.csv", "node_label_check.csv", "kgx_merged_concepts.csv"):
        continue
    print("\n==", os.path.basename(f))
    print(pd.read_csv(f).to_string(index=False))
print("\njudged:", numbers["rows_judged"], " errors:", numbers["rows_error"])
print(json.dumps(numbers["comparisons"], indent=1, default=float))

# The blind grades are scored by their own script.
subprocess.run([sys.executable, "-I", f"{ROOT}/scripts/16_score_grades.py"])
