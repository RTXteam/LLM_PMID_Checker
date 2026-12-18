"""Separate entity problems from predicate problems.

Three shares of supported (edge, PMID) pairs, each by majority of 9 votes and weighted to the whole KG:
  all pairs            67,344 pairs, fullest synonym list
  entities given       7,000 pairs; the LLM is also told the exact words PubTator tagged as subject and object,
                       i.e. PubTator's entity recognition is taken at its word
  entities accepted    the pairs of "all pairs" where the LLM finds both subject and object in the text
                       (in at least 5 of 9 votes), so that only the predicate can be wrong
Output: results/tables/predicate_only.csv
"""
import glob
import os
import sqlite3

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = ["subject_curie", "predicate", "object_curie", "PMID"]
pop = pd.read_csv(f"{ROOT}/results/population.csv").set_index("predicate").pairs_with_abstract.drop("ALL")


def votes(*groups):
    """Majority verdict and majority 'both entities mentioned' per pair, from repeats r01..r09."""
    files = [f for g in groups for i in range(1, 10) for f in glob.glob(f"{ROOT}/results/judgments/votes/{g}/r{i:02d}/shard*.db")]
    d = pd.concat([pd.read_sql("SELECT subject_curie, predicate, object_curie, PMID, support, subject_mentioned = 'True' AND object_mentioned = 'True' AS both "
                               "FROM evaluations WHERE support != 'error'", sqlite3.connect(f"file:{f}?mode=ro", uri=True)) for f in files])
    n = d.assign(yes=d.support == "yes", no=d.support == "no", maybe=d.support == "maybe").groupby(KEY)[["yes", "maybe", "no", "both"]].sum()
    top = n[["yes", "maybe", "no"]].max(axis=1)
    return pd.DataFrame(dict(yes=(n.yes == top) & (n.maybe < top) & (n.no < top), both=n.both >= 5)).reset_index()


def share(d, keep):
    """Weighted share of supported pairs among the kept ones, 95% CI (stratified ratio estimator)."""
    size = d.groupby("predicate").size()
    w = d.predicate.map(pop) / d.predicate.map(size)
    y, k = (d.yes & keep).astype(float), keep.astype(float)
    r = (w * y).sum() / (w * k).sum()
    resid = (y - r * k) / (w * k).sum()
    var = sum(pop[p] ** 2 * max(0, 1 - size[p] / pop[p]) / size[p] * resid[d.predicate == p].var(ddof=1) for p in size.index)
    return 100 * r, 196 * np.sqrt(var), int(keep.sum())


everything, tagged = votes("deep", "wide"), votes("tagged")
rows = []
for p in [None] + list(pop.index):
    row = dict(predicate=p[8:] if p else "ALL (weighted)")
    for name, d, only_accepted in [("all_pairs", everything, False), ("entities_given", tagged, False), ("entities_accepted", everything, True)]:
        x = (d if p is None else d[d.predicate == p]).reset_index(drop=True)
        a, ci, n = share(x, x.both if only_accepted else pd.Series(True, x.index))
        row.update({name: a, f"{name}_lo": a - ci, f"{name}_hi": a + ci, f"{name}_n": n})
    x = (everything if p is None else everything[everything.predicate == p])
    row["both_entities_accepted_pct"] = share(x.assign(yes=x.both).reset_index(drop=True), pd.Series(True, range(len(x))))[0]
    rows.append(row)
t = pd.DataFrame(rows).round(2)
t.to_csv(f"{ROOT}/results/tables/predicate_only.csv", index=False)
print(t.to_string(index=False))
x = tagged
print("tagged words, entities accepted as well: %.1f +- %.1f (n=%d)" % share(x, x.both), "| entities accepted in %.1f%%" % share(x.assign(yes=x.both), pd.Series(True, x.index))[0])
