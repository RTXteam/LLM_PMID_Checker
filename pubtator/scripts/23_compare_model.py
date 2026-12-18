"""Compare a model with gpt-oss-120b on the same pairs, with the same prompt and synonyms.

  python -I scripts/23_compare_model.py --model qwen3.8-27b

Input : results/judgments/models/<model>/{labeled.db,control,deep/r01..r09,wide/r01} from 21_run_model.sh
        results/judgments/votes/{deep,wide}, control_babel, results/judge_check/120b_title_abstract_babel.db (gpt-oss-120b)
        grades/astra_6.3_max.csv
Output: reports/<model>/tables/*.csv and reports/<model>/figures/*.png

"One pass" of gpt-oss is the average of its nine passes; of the model it is its first pass over the 67,344 pairs.
Percentages are weighted to the whole KGX by predicate. 95% CIs are for the sampling of pairs (stratified, paired for differences).
"""
import argparse
import glob
import os
import re
import sqlite3
from math import comb

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J, KEY, V = f"{ROOT}/results/judgments", ["subject_curie", "predicate", "object_curie", "PMID"], ["yes", "maybe", "no"]
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--votes", type=int, default=9, help="votes per pair on the 7,000 pairs")
args = ap.parse_args()
M = f"{J}/models/{args.model}"
OUT = f"{ROOT}/reports/{args.model}"
for d in ("tables", "figures"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
pop = pd.read_csv(f"{ROOT}/results/population.csv").set_index("predicate").pairs_with_abstract.drop("ALL")


def load(folder, column="support"):
    parts = [pd.read_sql("SELECT * FROM evaluations", sqlite3.connect(f"file:{f}?mode=ro", uri=True)) for f in sorted(glob.glob(f"{folder}/shard*.db"))]
    d = pd.concat(parts).set_index(KEY)
    d["both"] = (d.subject_mentioned == "True") & (d.object_mentioned == "True")
    return d[column].rename(os.path.basename(folder))


def passes(base, group, n, column="support"):
    return pd.concat([load(f"{base}/{group}/r{i:02d}", column) for i in range(1, n + 1)], axis=1)


def weights(index):
    p = pd.Series(index.get_level_values("predicate"), index=index)
    return p.map(pop / pop.sum()).astype(float) / p.map(p.value_counts())


def estimate(x, w):
    """Weighted mean of one number per pair and the half-width of its 95% CI."""
    w = w / w.sum()
    h = x.index.get_level_values("predicate")
    var = sum(w[h == p].sum() ** 2 * x[h == p].var(ddof=1) / (h == p).sum() * max(0, 1 - (h == p).sum() / pop[p]) for p in set(h))
    return (x * w).sum(), 1.96 * np.sqrt(var)


def majority(X):
    c = pd.DataFrame({v: (X == v).sum(axis=1) for v in V})
    top = c.max(axis=1)
    return c.idxmax(axis=1).where(c.eq(top, axis=0).sum(axis=1) == 1, "maybe")


def save(rows, name, digits=2):
    t = pd.DataFrame(rows).round(9).round(digits)      # first to 9 digits: summation order must not flip a rounding
    t.to_csv(f"{OUT}/tables/{name}.csv", index=False)
    print(f"\n== {name}\n{t.to_string(index=False)}")
    return t


def wilson(k, n):
    z, p = 1.96, k / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * (mid - half), 100 * (mid + half)


def mcnemar(a, b):
    """Exact two-sided p-value for paired right/wrong answers of two judges."""
    x, y = int((a & ~b).sum()), int((~a & b).sum())
    n, k = x + y, min(x, y)
    return x, y, min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


ref_deep, ref_wide = passes(f"{J}/votes", "deep", 9), passes(f"{J}/votes", "wide", 9)
new_deep = passes(M, "deep", args.votes)
ref9 = pd.concat([ref_deep, ref_wide])
new1 = pd.concat([new_deep.r01, load(f"{M}/wide/r01")]).reindex(ref9.index)
NV = min(args.votes, new_deep.shape[1])    # same number of votes for both models in the majority/stability tables
ref_deep, new_deep = ref_deep.iloc[:, :NV], new_deep.iloc[:, :NV]
assert new1.notna().all() and len(new1) == 67344
w = weights(ref9.index)
pred = ref9.index.get_level_values("predicate")
groups = [("ALL (weighted)", np.ones(len(w), bool))] + [(p[8:], pred == p) for p in pop.index]

# 1. base rates on the main sample, one pass
rows = []
for name, k in groups:
    r = dict(predicate=name, pairs=int(k.sum()))
    for v in V:
        old, new = (ref9[k] == v).mean(axis=1) * 100, (new1[k] == v) * 100.0
        (a, _), (b, bi), (d, di) = estimate(old, w[k]), estimate(new, w[k]), estimate(new - old, w[k])
        r.update({f"{v}_gpt_oss": a, f"{v}_model": b, f"{v}_model_lo": b - bi, f"{v}_model_hi": b + bi, f"{v}_diff": d, f"{v}_diff_lo": d - di, f"{v}_diff_hi": d + di})
    rows.append(r)
base = save(rows, "base_rates")

# 2. the same with majority votes, on the 7,000 pairs judged nine times by both
ref_maj, new_maj = majority(ref_deep), majority(new_deep).reindex(ref_deep.index)
wd, pd_ = weights(ref_deep.index), ref_deep.index.get_level_values("predicate")
rows = []
for name, k in [("ALL (weighted)", np.ones(len(wd), bool))] + [(p[8:], pd_ == p) for p in pop.index]:
    r = dict(predicate=name, pairs=int(k.sum()))
    for v in V:
        (a, _), (b, _), (d, di) = (estimate(x, wd[k]) for x in ((ref_maj[k] == v) * 100.0, (new_maj[k] == v) * 100.0, ((new_maj[k] == v) * 100.0) - ((ref_maj[k] == v) * 100.0)))
        r.update({f"{v}_gpt_oss": a, f"{v}_model": b, f"{v}_diff": d, f"{v}_diff_lo": d - di, f"{v}_diff_hi": d + di})
    rows.append(r)
save(rows, "majority_rates_7000_pairs")

# 3. agreement pair by pair, next to gpt-oss against itself
rows = []
for name, a, b, ww in [("model vs gpt-oss, one pass", new1, ref9.r01, w), ("gpt-oss vs gpt-oss, two passes", ref9.r02, ref9.r01, w),
                       ("model vs model, two passes", new_deep.r02, new_deep.r01, weights(new_deep.index)), (f"model vs gpt-oss, majority of {NV}", new_maj, ref_maj, wd)]:
    b = b.reindex(a.index)
    rows.append(dict(comparison=name, pairs=len(a), same_verdict=100 * (ww.reindex(a.index) * (a == b)).sum(), same_supported_or_not=100 * (ww.reindex(a.index) * ((a == "yes") == (b == "yes"))).sum(),
                     kappa=cohen_kappa_score(a, b)))
save(rows, "agreement")
pd.crosstab(ref9.r01, new1, rownames=["gpt-oss"], colnames=["model"]).to_csv(f"{OUT}/tables/confusion.csv")

# 4. how stable is a verdict?
rows = []
for name, X in [("gpt-oss-120b", ref_deep), (args.model, new_deep)]:
    ww, n = weights(X.index), X.shape[1]
    share = pd.DataFrame({v: (X == v).mean(axis=1) for v in V})
    y = share.yes
    rows.append(dict(model=name, votes=n, always_same_verdict=100 * (ww * (share.max(axis=1) == 1)).sum(), yes_and_not_yes_seen=100 * (ww * ((y > 0) & (y < 1))).sum(),
                     chance_share_of_variance=100 * (ww * y * (1 - y)).sum() * n / (n - 1) / ((ww * y).sum() * (1 - (ww * y).sum())), unusable=int((~X.isin(V)).sum().sum())))
save(rows, "stability", 1)

# 5. against the blind grades, the labeled triples and the wrong triples
rows, pairs_ = [], duckdb.sql(f"SELECT item, {', '.join(KEY)} FROM '{ROOT}/data/samples/blind_items.parquet'").df()
g = pd.read_csv(f"{ROOT}/grades/astra_6.3_max.csv").set_index(KEY).verdict
h = g == "yes"
old1, new_1 = ((ref_deep.loc[g.index] == "yes").eq(h, axis=0).mean(axis=1)), ((new_deep.loc[g.index] == "yes").eq(h, axis=0).mean(axis=1))
a, b = (ref_maj.loc[g.index] == "yes") == h, (new_maj.loc[g.index] == "yes") == h
x, y, p = mcnemar(a, b)
for name, one, maj, m in [("gpt-oss-120b", old1, a, ref_maj), (args.model, new_1, b, new_maj)]:
    acc = wilson(maj.sum(), len(maj))
    yes = m.loc[g.index] == "yes"
    rows.append(dict(test="140 pairs graded by Astra 6.3 Max", judge=name, n=len(h), agree_one_pass=100 * one.mean(), agree=acc[0], lo=acc[1], hi=acc[2],
                     precision=100 * h[yes].mean(), recall=100 * yes[h].mean(), only_this_one_right=x if m is ref_maj else y, p_value=p))
lab = {n: pd.read_sql("SELECT * FROM evaluations", sqlite3.connect(f)).set_index(KEY) for n, f in
       [("gpt-oss-120b", f"{ROOT}/results/judge_check/120b_title_abstract_babel.db"), (args.model, f"{M}/labeled.db")]}
truth = lab["gpt-oss-120b"].ground_truth.str.lower() == "true"
right = {n: (d.support.reindex(truth.index) == "yes") == truth for n, d in lab.items()}
x, y, p = mcnemar(right["gpt-oss-120b"], right[args.model])
for n in lab:
    acc, yes = wilson(right[n].sum(), len(truth)), lab[n].support.reindex(truth.index) == "yes"
    rows.append(dict(test="219 labeled triples", judge=n, n=len(truth), agree_one_pass=acc[0], agree=acc[0], lo=acc[1], hi=acc[2], precision=100 * truth[yes].mean(), recall=100 * yes[truth].mean(),
                     only_this_one_right=x if n == "gpt-oss-120b" else y, p_value=p))
save(rows, "accuracy")
# by predicate (20 graded pairs each, so only large differences mean anything), and the whole-KGX rate corrected with
# the grades: the model's rate on the 67,344 pairs plus the weighted mean of (grade - model) on the graded pairs
gp = g.index.get_level_values("predicate")
rows = [dict(predicate=p[8:], graded=int((gp == p).sum()), astra_yes=100 * h[gp == p].mean(), gpt_oss_yes=100 * (ref_maj.loc[g.index][gp == p] == "yes").mean(),
             model_yes=100 * (new_maj.loc[g.index][gp == p] == "yes").mean(), gpt_oss_agrees=100 * a[gp == p].mean(), model_agrees=100 * b[gp == p].mean()) for p in pop.index]
save(rows, "accuracy_by_predicate", 1)
rows, wg = [], weights(g.index)
for name, m, rate in [("gpt-oss-120b", ref_maj, "yes_gpt_oss"), (args.model, new_maj, "yes_model")]:
    d, ci = estimate(h.astype(float) * 100 - (m.loc[g.index] == "yes") * 100.0, wg)
    rows.append(dict(judge=name, supported_one_pass=base.loc[0, rate], grades_minus_judge=d, corrected=base.loc[0, rate] + d, lo=base.loc[0, rate] + d - ci, hi=base.loc[0, rate] + d + ci))
save(rows, "corrected_with_grades")
rows = []
for n, folder in [("gpt-oss-120b", f"{J}/control_babel"), (args.model, f"{M}/control")]:
    c = load(folder)
    rows.append(dict(judge=n, wrong_triples=len(c), accepted_yes=100 * (c == "yes").mean(), yes_or_maybe=100 * c.isin(["yes", "maybe"]).mean()))
save(rows, "wrong_triples")

# 6. entities found, and support if both are found (one pass)
ref_both, new_both = pd.concat([load(f"{J}/votes/deep/r01", "both"), load(f"{J}/votes/wide/r01", "both")]).reindex(w.index), pd.concat([load(f"{M}/deep/r01", "both"), load(f"{M}/wide/r01", "both")]).reindex(w.index)
rows = []
for name, k in groups:
    r = dict(predicate=name)
    for n, s, bt in [("gpt_oss", ref9.r01, ref_both), ("model", new1, new_both)]:
        ww = w[k]
        r[f"both_found_{n}"] = 100 * (ww * bt[k]).sum() / ww.sum()
        r[f"yes_if_both_found_{n}"] = 100 * (ww * ((s[k] == "yes") & bt[k])).sum() / (ww * bt[k]).sum()
    rows.append(r)
save(rows, "entities_found", 1)

# 7. speed, from the logs of the long runs (not kept in git; the stored table is kept if there are none)
rows = []
for n, folder in [("gpt-oss-120b", f"{ROOT}/logs/judgments/votes/wide/r0[1-9]"), (args.model, f"{ROOT}/logs/judgments/models/{args.model}/wide/r01")]:
    rate, tokens, runs = 0, [], glob.glob(folder)
    for d in runs:
        for f in glob.glob(f"{d}/shard*.log"):
            text = open(f, errors="replace").read()
            done = [(int(a.replace(",", "")), float(b)) for a, b in re.findall(r"Newly evaluated: ([\d,]+) rows in ([\d.]+)s", text)]
            rate += sum(x for x, _ in done) / sum(x for _, x in done) if done else 0
            tokens += [int(x) for x in re.findall(r"completion=(\d+)", text)]
    if rate:
        rate /= len(runs)
        rows.append(dict(model=n, judgments_per_s_both_gpus=rate, mean_output_tokens=np.mean(tokens), days_for_whole_kgx=pop.sum() / rate / 86400))
if len(rows) == 2:
    save(rows, "speed")

# figures
BLUE, GRAY, RED, LIGHT, INK, MUTED = "#257de0", "#d4d4d4", "#ec4647", "#9cc5f2", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "ytick.color": INK, "xtick.color": MUTED, "font.family": "DejaVu Sans"})


def finish(fig, ax, name, label):
    ax.set_xlim(0, 100); ax.invert_yaxis(); ax.set_xlabel(label); ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.spines["bottom"].set_color("#cccccc")
    fig.savefig(f"{OUT}/figures/{name}.png", dpi=180, bbox_inches="tight", facecolor="white"); plt.close(fig)


fig, ax = plt.subplots(figsize=(8.2, 1.9))
for i, (name, col) in enumerate([("gpt-oss-120b", "gpt_oss"), (args.model, "model")]):
    left = 0
    for v, c, l in zip(V, (BLUE, GRAY, RED), ("supported", "maybe", "not supported")):
        x = base.loc[0, f"{v}_{col}"]
        ax.barh(i, x, left=left, height=0.62, color=c, edgecolor="white", linewidth=1.5, label=l if i == 0 else None)
        ax.text(left + x / 2, i, f"{x + 1e-9:.1f}", ha="center", va="center", color=INK if c == GRAY else "white"); left += x
ax.set_yticks([0, 1], ["gpt-oss-120b", args.model])
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, handlelength=1)
finish(fig, ax, "fig1_base_rates", "% of (edge, PMID) pairs, weighted to the whole KGX")
fig, ax = plt.subplots(figsize=(8.2, 4.4))
order = [0] + base.loc[1:].sort_values("yes_gpt_oss", ascending=False).index.tolist()
pos = [0] + [i + 0.5 for i in range(1, len(order))]
for y, i in zip(pos, order):
    a, b = base.loc[i, "yes_gpt_oss"], base.loc[i, "yes_model"]
    ax.plot([a, b], [y, y], color="#cccccc", lw=2, zorder=1)
    ax.scatter(a, y, s=75, color=LIGHT, zorder=2, label="gpt-oss-120b" if y == 0 else None)
    ax.scatter(b, y, s=75, color=BLUE, zorder=3, label=args.model if y == 0 else None)
    lo, hi = min(a, b), max(a, b)
    ax.text(lo - 2, y, f"{lo:.0f}", ha="right", va="center", color=INK if lo == b else MUTED); ax.text(hi + 2, y, f"{hi:.0f}", ha="left", va="center", color=INK if hi == b else MUTED)
ax.set_yticks(pos, ["All predicates" if i == 0 else base.loc[i, "predicate"].replace("treats_or_applied_or_", "treats_or_applied_or_\n") for i in order])
ax.get_yticklabels()[0].set_fontweight("bold"); ax.xaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handletextpad=0.2)
finish(fig, ax, "fig2_supported_by_predicate", "% supported, one pass")
