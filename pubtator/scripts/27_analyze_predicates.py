"""Analyze the predicate experiment: the same pairs judged under different predicates.

Input : results/judgments/predicates/r01 (26_run_predicates.sh), data/samples/predicate_arms.parquet,
        results/tables/relation_types.csv (how many KGX pairs each PubTator relation type has)
Output: results/tables/predicates_by_arm.csv       yes / maybe / no per relation type and candidate predicate, all pairs and
                                                   pairs where the LLM found both entities under the current predicate
        results/tables/predicates_scenarios.csv    whole-KGX share supported under whole mappings (current, PubTator's own, proposed, ...)
        results/tables/predicates_priority.csv     changes ranked by how many KGX pairs would become supported
        results/figures/predicates.png

Within a relation type the pairs are a simple random sample, so rates are not weighted. Differences to the current
predicate are paired (same pairs). Whole-KGX figures weight each relation type by its number of (edge, PMID) pairs.
"""
import glob
import os
import sqlite3

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = ["subject_curie", "predicate", "object_curie", "PMID"]
v = pd.concat([pd.read_sql("SELECT subject_curie, predicate, object_curie, PMID, support, subject_mentioned = 'True' AND object_mentioned = 'True' AS both "
                           "FROM evaluations", sqlite3.connect(f"file:{f}?mode=ro", uri=True)) for f in glob.glob(f"{ROOT}/results/judgments/predicates/r01/shard*.db")])
arms = duckdb.sql(f"SELECT * FROM '{ROOT}/data/samples/predicate_arms.parquet'").df()
d = arms.merge(v, on=KEY)
assert len(d) == len(arms) == len(v)
d = d[d.support != "error"]
d["pair"] = d.edge_id + "|" + d.PMID
current = d[d.role == "current"].set_index("pair")
d["accepted"] = d.pair.map(current.both.astype(bool))                   # both entities found under the current predicate
d["yes"], d["yes_current"] = (d.support == "yes") * 100.0, d.pair.map((current.support == "yes") * 100.0)
rt = pd.read_csv(f"{ROOT}/results/tables/relation_types.csv")
kg = rt[rt.relation != "(no match)"].groupby("relation").pairs_with_abstract.sum()


def wilson(k, n):
    z, p = 1.96, k / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * (mid - half), 100 * (mid + half)


rows = []
pairs_per_relation = d.groupby("relation").pair.nunique()
for (rel, pred, role), g in d.groupby(["relation", "predicate", "role"]):
    covers = g.pair.nunique() / pairs_per_relation[rel]     # some candidates only fit some entity types
    for subset, x in (("all pairs", g), ("both entities found", g[g.accepted])):
        n = len(x)
        diff = x.yes - x.yes_current
        rows.append(dict(relation=rel, kgx_pairs=int(kg[rel]), predicate=pred, role=role, subset=subset, pairs=n,
                         yes=wilson((x.support == "yes").sum(), n)[0], yes_lo=wilson((x.support == "yes").sum(), n)[1], yes_hi=wilson((x.support == "yes").sum(), n)[2],
                         maybe=100 * (x.support == "maybe").mean(), no=100 * (x.support == "no").mean(),
                         vs_current=diff.mean(), vs_current_lo=diff.mean() - 1.96 * diff.std(ddof=1) / np.sqrt(n), vs_current_hi=diff.mean() + 1.96 * diff.std(ddof=1) / np.sqrt(n),
                         share_of_relation=100 * covers, extra_supported_kgx_pairs=int(round(diff.mean() / 100 * kg[rel] * covers))))
t = pd.DataFrame(rows).round(2)
order = {"current": 0, "pubtator": 1, "alternative": 2, "baseline": 3}
t = t.sort_values(["subset", "kgx_pairs", "relation", "role", "yes"], key=lambda s: s.map(order) if s.name == "role" else s, ascending=[True, False, True, True, False])
t.to_csv(f"{ROOT}/results/tables/predicates_by_arm.csv", index=False)
print(t[t.subset == "all pairs"].drop(columns=["subset", "yes_lo", "yes_hi", "vs_current_lo", "vs_current_hi"]).to_string(index=False))

# whole-KGX scenarios: one predicate per relation type
w = kg / kg.sum()


def scenario(pick, only_found=False):
    """pick: relation -> predicate. Weighted share supported and its 95% CI (independent strata)."""
    est = var = 0
    for rel, pred in pick.items():
        x = d[(d.relation == rel) & (d.predicate == pred) & (d.accepted | (not only_found))].yes / 100
        est += w[rel] * x.mean()
        var += w[rel] ** 2 * x.var(ddof=1) / len(x)
    return 100 * est, 196 * np.sqrt(var)


cur = d[d.role == "current"].groupby("relation").predicate.first()
pub = d[d.role == "pubtator"].groupby("relation").predicate.first()
# Proposed mapping, by rule: per relation type, the Biolink predicate with the highest share supported among the current one and
# the alternatives that fit all of its pairs (related_to excluded: it says almost nothing). Chosen on the same pairs it is
# scored on, so slightly optimistic.
a = t[(t.subset == "all pairs") & t.role.isin(["current", "alternative"]) & (t.share_of_relation > 99.9)]
PROPOSED = a.sort_values("yes").groupby("relation").predicate.last().to_dict()
print("proposed:", PROPOSED)
rows = []
for name, pick in [("current mapping", cur.to_dict()), ("PubTator's own relation types and definitions", pub.to_dict()),
                   ("proposed Biolink mapping", PROPOSED), ("biolink:related_to for every relation type (ceiling)", {r: "biolink:related_to" for r in cur.index})]:
    for subset, only in (("all pairs", False), ("both entities found", True)):
        a, ci = scenario(pick, only)
        rows.append(dict(scenario=name, subset=subset, supported=a, lo=a - ci, hi=a + ci))
s = pd.DataFrame(rows).round(2)
s.to_csv(f"{ROOT}/results/tables/predicates_scenarios.csv", index=False)
print("\n", s.to_string(index=False))
print("\nrelation types weight:", (100 * w).round(2).to_dict())

pr = t[(t.subset == "all pairs") & t.role.isin(["pubtator", "alternative"]) & (t.vs_current_lo > 0)].sort_values("extra_supported_kgx_pairs", ascending=False)
pr = pr[["relation", "predicate", "role", "share_of_relation", "yes", "vs_current", "vs_current_lo", "vs_current_hi", "extra_supported_kgx_pairs"]]
pr.to_csv(f"{ROOT}/results/tables/predicates_priority.csv", index=False)
print("\n", pr.to_string(index=False))

# check: the current-predicate arm against the stored gpt-oss votes on the same pairs (nine passes, same settings)
stored = []
for f in glob.glob(f"{ROOT}/results/judgments/votes/*/r0[1-9]/shard*.db"):
    stored.append(pd.read_sql("SELECT subject_curie, predicate, object_curie, PMID, support = 'yes' AS yes FROM evaluations", sqlite3.connect(f"file:{f}?mode=ro", uri=True)))
stored = pd.concat(stored).groupby(KEY).yes.mean().rename("stored_yes").reset_index()
c = d[d.role == "current"].merge(stored, on=KEY)
print(f"\ncheck on {len(c):,} pairs: current-predicate arm {c.yes.mean():.2f}% supported, stored votes {100 * c.stored_yes.mean():.2f}%")

# figure: share supported per candidate predicate, one row per relation type
BLUE, LIGHT, GRAY, INK, MUTED = "#257de0", "#9cc5f2", "#bbbbbb", "#191919", "#666666"
a = t[t.subset == "all pairs"]
rels = a.groupby("relation").kgx_pairs.first().sort_values(ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(9, 5.2))
style = {"current": ("o", INK, 70), "pubtator": ("s", BLUE, 60), "alternative": ("o", LIGHT, 45), "baseline": ("^", GRAY, 45)}
for y, rel in enumerate(rels):
    g = a[a.relation == rel]
    ax.plot([g.yes.min(), g.yes.max()], [y, y], color="#e5e5e5", lw=1.5, zorder=1)
    for r in g.itertuples():
        m, col, size = style[r.role]
        ax.scatter(r.yes, y, marker=m, s=size, color=col, zorder=3 if r.role == "current" else 2)
for role, label in (("current", "current mapping"), ("pubtator", "PubTator's own"), ("alternative", "other Biolink predicates"), ("baseline", "related_to")):
    m, col, size = style[role]
    ax.scatter([], [], marker=m, s=size, color=col, label=label)
ax.set_yticks(range(len(rels)), [f"{r} ({100 * w[r]:.1f}% of pairs)" if w[r] >= 0.001 else f"{r} (<0.1% of pairs)" for r in rels])
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% of pairs supported by the abstract (one pass, gpt-oss-120b)")
ax.xaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, handletextpad=0.3)
os.makedirs(f"{ROOT}/results/figures", exist_ok=True)
fig.savefig(f"{ROOT}/results/figures/predicates.png", dpi=180, bbox_inches="tight", facecolor="white")
