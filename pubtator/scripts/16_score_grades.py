"""Compare the blind grades (OpenAI Astra 6.3 Max, see README) with the LLM verdicts. CPU only, about a minute; can run while the GPUs are busy.

  python -I scripts/16_score_grades.py [--grades grades/astra_6.3_max.csv] [--out results/grades]

--grades also takes a filled-in spreadsheet from 08c_make_grading_sheet.py; any number of rows may be graded.
In the output, "human" stands for the grader.

Input : the grades and the finished runs in results/judgments/
Output: <out>/grades.csv              grades without the abstracts
        <out>/agreement.csv           every LLM configuration against the grades
        <out>/confusion_main.csv      main run: LLM verdict x human verdict
        <out>/by_predicate.csv        share supported, human and LLM
        <out>/reasons.csv             reasons given for "no" / "maybe"
        <out>/votes.csv               one pass against a majority of 30 votes, and agreement where the LLM is sure or unsure
        <out>/disagreements.csv       rows where the LLM and the human differ on supported or not
"""
import argparse
import glob
import os
import sqlite3

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = ["subject_curie", "predicate", "object_curie", "PMID"]
RUNS = {"upstream_120b": "as shipped: abstract, Node Normalizer names", "title_120b": "+ title",
        "main_120b": "+ title, MeSH / Gene names (main run)", "repeat_120b": "main run repeated",
        "babel_only_120b": "+ title, Babel names", "babel_120b": "+ title, MeSH / Gene / Babel names",
        "mentions_120b": "main run + words PubTator tagged", "pubtator_defs_120b": "main run, PubTator definitions",
        "title_syn_20b": "main run with the 20b model"}
ap = argparse.ArgumentParser()
ap.add_argument("--grades", default=f"{ROOT}/grades/astra_6.3_max.csv")
ap.add_argument("--out", default=f"{ROOT}/results/grades")
args = ap.parse_args()


def wilson(k, n):
    z, p = 1.96, k / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * (mid - half), 100 * (mid + half)


if args.grades.endswith(".xlsx"):
    g = pd.read_excel(args.grades, sheet_name="Grade").rename(columns={"#": "item", "Your verdict": "verdict", "If not yes: main reason": "reason", "Notes": "notes"})
else:
    g = pd.read_csv(args.grades)
g = pd.DataFrame(dict(item=g.item, human=g.verdict.astype("string").str.strip().str.lower(), reason=g.reason, notes=g.notes))
unknown = g[g.human.notna() & ~g.human.isin(["yes", "no", "maybe"])]
if len(unknown):
    print("ignored, verdict not yes/no/maybe:", unknown[["item", "human"]].values.tolist())
g = g[g.human.isin(["yes", "no", "maybe"])]
if g.empty:
    raise SystemExit("no grades in the sheet yet")
items = duckdb.sql(f"SELECT item, subject_curie, predicate, object_curie, PMID FROM '{ROOT}/data/samples/blind_items.parquet'").df()
g = items.merge(g, on="item").sort_values("item")
os.makedirs(args.out, exist_ok=True)
g.to_csv(f"{args.out}/grades.csv", index=False)
print(f"graded: {len(g)} of {len(items)};  yes {sum(g.human == 'yes')}, maybe {sum(g.human == 'maybe')}, no {sum(g.human == 'no')}")


def load(run):
    files = sorted(glob.glob(f"{ROOT}/results/judgments/{run}/shard*.db"))
    if not files:
        return None
    d = pd.concat([pd.read_sql("SELECT subject_curie, predicate, object_curie, PMID, subject_name, object_name, support, reasoning FROM evaluations",
                               sqlite3.connect(f"file:{f}?mode=ro", uri=True)) for f in files])
    m = g.merge(d, on=KEY)
    return m if len(m) == len(g) else None            # skip runs that are still going


rows = []
for run, label in RUNS.items():
    m = load(run)
    if m is None:
        continue
    h, l = m.human == "yes", m.support == "yes"
    acc, lo, hi = wilson((h == l).sum(), len(m))
    rows.append(dict(configuration=label, rows=len(m), agree_on_supported=acc, lo=lo, hi=hi, same_of_three=100 * (m.human == m.support).mean(),
                     kappa_three=cohen_kappa_score(m.human, m.support), human_yes=h.sum(), llm_yes=l.sum(), both_yes=(h & l).sum(),
                     llm_yes_confirmed=100 * (h & l).sum() / max(1, l.sum()), human_yes_found=100 * (h & l).sum() / max(1, h.sum())))
    if run == "main_120b":
        pd.crosstab(m.support, m.human).to_csv(f"{args.out}/confusion_main.csv")
        t = m.assign(human_yes=h, llm_yes=l).groupby("predicate").agg(rows=("item", "size"), human_yes=("human_yes", "mean"), llm_yes=("llm_yes", "mean"))
        (t.assign(human_yes=100 * t.human_yes, llm_yes=100 * t.llm_yes)).round(1).to_csv(f"{args.out}/by_predicate.csv")
        m[h != l][["item", "PMID", "subject_name", "predicate", "object_name", "human", "support", "reason", "notes", "reasoning"]].rename(
            columns={"support": "llm", "reasoning": "llm_reasoning"}).to_csv(f"{args.out}/disagreements.csv", index=False)
votes = f"{ROOT}/results/tables/votes_per_pair.csv"          # written by 18_analyze_votes.py
if os.path.exists(votes):
    d = pd.read_csv(votes).query("sample == 'deep'")
    m = g.merge(d, on=KEY, suffixes=("_human", ""))
    h, p = m.human == "yes", m.yes / (m.yes + m.maybe + m.no)
    one, maj = np.where(h, p, 1 - p), h == (m.majority == "yes")
    unsure = p.between(0.2, 0.8)
    v = [dict(rows=len(m), what="all graded pairs", one_pass_agrees=100 * one.mean(), majority_agrees=100 * maj.mean())]
    v += [dict(rows=int(k.sum()), what=w, one_pass_agrees=100 * one[k].mean(), majority_agrees=100 * maj[k].mean())
          for k, w in [(~unsure, "LLM sure (yes in <20% or >80% of 30 repeats)"), (unsure, "LLM unsure (yes in 20-80%)")] if k.any()]
    pd.DataFrame(v).round(1).to_csv(f"{args.out}/votes.csv", index=False)
    print(pd.DataFrame(v).round(1).to_string(index=False))
table = pd.DataFrame(rows).round(2)
table.to_csv(f"{args.out}/agreement.csv", index=False)
g[g.human != "yes"].groupby(["human", "reason"], dropna=False).size().rename("rows").to_csv(f"{args.out}/reasons.csv")
print(table.drop(columns=["both_yes"]).to_string(index=False, max_colwidth=44))

# ---- What do the grades imply for the whole KG? Standard difference estimator: LLM result on the large sample
# plus the average (human - LLM) on the graded pairs, weighted by predicate. n is small, so the interval is wide.
big = f"{ROOT}/results/tables/votes_single_vs_majority.csv"
if os.path.exists(votes) and os.path.exists(big):
    pop = pd.read_csv(f"{ROOT}/results/population.csv").set_index("predicate").pairs_with_abstract.drop("ALL")
    W = pop / pop.sum()
    m = g.merge(pd.read_csv(votes).query("sample == 'deep'"), on=KEY)
    h, l = (m.human == "yes").astype(float), (m.majority == "yes").astype(float)
    related = m.human.eq("yes") | m.reason.isin(["related, but not in this way", "wrong sign or direction"])

    def strat(x):
        s = x.groupby(m.predicate).agg(["mean", "var", "size"])
        return 100 * (W[s.index] * s["mean"]).sum(), 196 * np.sqrt((W[s.index] ** 2 * s["var"] / s["size"]).sum())
    if m.groupby("predicate").size().min() >= 2 and m.predicate.nunique() == len(W):
        llm = pd.read_csv(big).iloc[0].yes_majority
        rows = []
        for what, x in [("supported, graded pairs only: human", h), ("supported, graded pairs only: LLM majority", l),
                        ("human minus LLM", h - l), ("human: supported, or related in some other way", related.astype(float))]:
            a, ci = strat(x)
            rows.append(dict(what=what, pct=a, lo=a - ci, hi=a + ci))
        a, ci = strat(h - l)
        rows.append(dict(what="supported, whole KG: LLM majority on 67,344 pairs, corrected with the grades", pct=llm + a, lo=llm + a - ci, hi=llm + a + ci))
        out = pd.DataFrame(rows).round(1)
        out.to_csv(f"{args.out}/kg_estimate.csv", index=False)
        print(out.to_string(index=False))
    t = pd.crosstab(m.predicate.str[8:], m.human.where(m.human == "yes", m.reason)).astype(int)
    t["llm_majority_yes"] = l.groupby(m.predicate.str[8:]).sum().astype(int)
    t.to_csv(f"{args.out}/reasons_by_predicate.csv")
    print(t.to_string())
    main = pd.concat([pd.read_sql("SELECT subject_curie, predicate, object_curie, PMID, subject_mentioned, object_mentioned FROM evaluations", sqlite3.connect(f"file:{f}?mode=ro", uri=True))
                      for f in glob.glob(f"{ROOT}/results/judgments/babel_120b/shard*.db")])
    q = g.merge(main, on=KEY)
    q["llm_finds"] = np.where((q.subject_mentioned == "True") & (q.object_mentioned == "True"), "both entities", "entity missing")
    t = pd.crosstab(q.human.where(q.human == "yes", q.reason), q.llm_finds)
    t.to_csv(f"{args.out}/reasons_vs_llm_mentions.csv")
    print(t.to_string())
