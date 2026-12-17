"""Does a majority vote change the results compared with judging each pair once?

Input : results/judgments/votes/{deep,tagged,wide}/r*/shard*.db  (see 17_run_votes.sh; only complete repeats are used)
Output (results/tables/):
        votes_single_vs_majority.csv   KG-wide and per predicate: one pass, majority vote, paired difference with 95% CI
        votes_totals.csv               spread of the KG-wide percentages from one pass to the next
        votes_stability.csv            how often the same pair gets the same verdict (30 repeats)
        votes_needed.csv               how well a majority of k votes reproduces the majority of the other repeats
        votes_variance.csv             variance of one verdict: real differences between pairs against chance
        votes_tagged_words.csv         the same comparison when the LLM also gets the words PubTator tagged
        votes_per_pair.csv             yes / maybe / no counts of every pair
        results/figures/votes.png

Majority verdict = the most frequent of yes / maybe / no; a tie for first place counts as "maybe".
One pass = the average over the repeats, i.e. what a single run gives on average.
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
TAB = f"{ROOT}/results/tables"
os.makedirs(f"{ROOT}/results/figures", exist_ok=True)
KEY = ["subject_curie", "predicate", "object_curie", "PMID"]
V = ["yes", "maybe", "no"]
pop = pd.read_csv(f"{ROOT}/results/population.csv").set_index("predicate").pairs_with_abstract.drop("ALL")


def load(group, sample):
    """Pairs x repeats table of verdicts; a repeat counts only if every pair of the sample is there."""
    size = duckdb.sql(f"SELECT count(*) FROM '{ROOT}/data/samples/{sample}.parquet'").fetchall()[0][0]
    columns = []
    for d in sorted(glob.glob(f"{ROOT}/results/judgments/votes/{group}/r*")):
        parts = [pd.read_sql(f"SELECT {', '.join(KEY)}, support FROM evaluations", sqlite3.connect(f"file:{f}?mode=ro", uri=True))
                 for f in glob.glob(f"{d}/shard*.db")]
        if parts and sum(map(len, parts)) == size:
            columns.append(pd.concat(parts).set_index(KEY).support.rename(os.path.basename(d)))
    return pd.concat(columns, axis=1) if columns else None


def weights(index):
    """Weight of each pair so that the sample represents the KG (sums to 1)."""
    p = pd.Series(index.get_level_values("predicate"), index=index)
    return p.map(pop / pop.sum()).astype(float) / p.map(p.value_counts())


def estimate(x, w):
    """Weighted mean of one number per pair with its 95% CI (stratified by predicate, finite-population corrected)."""
    h = x.index.get_level_values("predicate")
    var = 0
    for p in set(h):
        s = x[h == p]
        share = w[h == p].sum()
        var += share ** 2 * s.var(ddof=1) / len(s) * max(0, 1 - len(s) / pop[p])
    mean = (x * w).sum()
    return mean, 1.96 * np.sqrt(var)


def count(X):
    P = pd.DataFrame({v: (X == v).sum(axis=1) for v in V})
    top = P.max(axis=1)
    P["majority"] = P[V].idxmax(axis=1).where(P[V].eq(top, axis=0).sum(axis=1) == 1, "maybe")
    P["errors"] = (X == "error").sum(axis=1)
    return P


def compare(X, label):
    """One pass against the majority vote, for the whole KG and for each predicate."""
    P, w, rows = count(X), weights(X.index), []
    share = P[V].div(P[V].sum(axis=1), axis=0)
    h = X.index.get_level_values("predicate")
    for name, mask in [("ALL (weighted)", np.ones(len(X), bool))] + [(p[8:], h == p) for p in pop.index]:
        ww = w[mask] / w[mask].sum()
        r = dict(input=label, predicate=name, pairs=int(mask.sum()), votes=X.shape[1],
                 one_pass_differs_from_majority=100 * (ww * (1 - np.where(P.majority[mask] == "yes", share.yes[mask], 1 - share.yes[mask]))).sum())
        for v in V:
            single, maj = share.loc[mask, v] * 100, (P.majority[mask] == v) * 100.0
            (a, _), (b, bi), (d, ci) = estimate(single, ww), estimate(maj, ww), estimate(maj - single, ww)
            r.update({f"{v}_one_pass": a, f"{v}_majority": b, f"{v}_majority_lo": b - bi, f"{v}_majority_hi": b + bi,
                      f"{v}_difference": d, f"{v}_diff_lo": d - ci, f"{v}_diff_hi": d + ci})
        rows.append(r)
    return rows


deep, wide, tagged = load("deep", "compare"), load("wide", "pairs_rest"), load("tagged", "compare_mentions")
print("complete repeats:", {k: 0 if x is None else x.shape[1] for k, x in dict(deep=deep, wide=wide, tagged=tagged).items()})

# ---- 1. majority vote against one pass, on as many pairs as possible (odd number of votes)
k = min(9, deep.shape[1], wide.shape[1] if wide is not None else 9)
k -= 1 - k % 2
X = deep.iloc[:, :k] if wide is None else pd.concat([deep.iloc[:, :k], wide.iloc[:, :k]])
rows = compare(X, f"main sample, {k} votes")
if deep.shape[1] >= 11:
    rows += compare(deep, f"7,000 pairs, {deep.shape[1]} votes")
T = pd.DataFrame(rows).round(2)
T.to_csv(f"{TAB}/votes_single_vs_majority.csv", index=False)
print(T[T.predicate == "ALL (weighted)"].T.to_string())
print(T[T.input == T.input.iloc[0]][["predicate", "pairs", "yes_one_pass", "yes_majority", "yes_difference", "yes_diff_lo", "yes_diff_hi",
                                    "one_pass_differs_from_majority"]].to_string(index=False))
P = pd.concat([count(deep).assign(sample="deep")] + ([count(wide).assign(sample="wide")] if wide is not None else []))
P.reset_index().to_csv(f"{TAB}/votes_per_pair.csv", index=False)
print("LLM errors:", int(P.errors.sum()))

# ---- 2. spread of the totals from pass to pass
w = weights(X.index)
t = pd.DataFrame({v: (X == v).mul(w, axis=0).sum() * 100 for v in V})
totals = pd.DataFrame(dict(mean=t.mean(), sd_between_passes=t.std(ddof=1), lowest=t.min(), highest=t.max())).round(3)
totals.assign(passes=X.shape[1], pairs=len(X)).to_csv(f"{TAB}/votes_totals.csv")
print(totals.to_string())

# ---- 3. stability of single pairs, from the deep repeats
N, w = deep.shape[1], weights(deep.index)
D = count(deep)
yes = D.yes / N
share = D[V] / N
h = deep.index.get_level_values("predicate")
rows = []
for name, mask in [("ALL (weighted)", np.ones(len(D), bool))] + [(p[8:], h == p) for p in pop.index]:
    ww, y, top = w[mask] / w[mask].sum(), yes[mask], share[mask].max(axis=1)
    rows.append(dict(predicate=name, always_same_verdict=100 * (ww * (top == 1)).sum(), same_verdict_90_percent_or_more=100 * (ww * (top >= 0.9)).sum(),
                     always_yes=100 * (ww * (y == 1)).sum(), never_yes=100 * (ww * (y == 0)).sum(), sometimes_yes=100 * (ww * ((y > 0) & (y < 1))).sum(),
                     close_call_yes_20_to_80_percent=100 * (ww * y.between(0.2, 0.8)).sum()))
S = pd.DataFrame(rows).round(1)
S.to_csv(f"{TAB}/votes_stability.csv", index=False)
print(S.to_string(index=False))

# ---- 4. votes needed: majority of k repeats against the majority of the remaining ones ("supported" or not)
Y = (deep == "yes").to_numpy()
rng = np.random.default_rng(0)
rows = []
for k in (1, 3, 5, 7, 9, 11, 15):
    if N - k < 9:
        continue
    agree = []
    for _ in range(100):
        o = rng.permutation(N)
        a, b = Y[:, o[:k]].mean(axis=1), Y[:, o[k:]].mean(axis=1)
        use = b != 0.5
        agree.append((w.values[use] * ((a > 0.5) == (b > 0.5))[use]).sum() / w.values[use].sum())
    rows.append(dict(votes=k, agrees_with_majority_of_the_other_repeats=100 * np.mean(agree)))
pd.DataFrame(rows).round(2).to_csv(f"{TAB}/votes_needed.csv", index=False)
if rows:
    print(pd.DataFrame(rows).round(1).to_string(index=False))

# ---- 5. where the variance of one "supported" verdict comes from
p = Y.mean(axis=1)
chance = (w * p * (1 - p)).sum() * N / max(1, N - 1)
total = (w * p).sum() * (1 - (w * p).sum())
pd.DataFrame([dict(total=total, chance=chance, between_pairs=total - chance, chance_pct=100 * chance / total)]).round(4).to_csv(f"{TAB}/votes_variance.csv", index=False)
print(f"variance of one verdict: {total:.3f}; chance accounts for {100 * chance / total:.1f}%")

# ---- 6. with the words PubTator tagged
if tagged is not None:
    k = min(tagged.shape[1], N)
    k -= 1 - k % 2
    rows = [r for x, label in [(deep, "synonym list"), (tagged, "synonym list + tagged words")] for r in compare(x.iloc[:, :k], label)]
    pd.DataFrame(rows).round(2).to_csv(f"{TAB}/votes_tagged_words.csv", index=False)
    print(pd.DataFrame(rows).query("predicate == 'ALL (weighted)'")[["input", "votes", "yes_one_pass", "yes_majority", "yes_difference", "yes_diff_lo", "yes_diff_hi"]].round(2).to_string(index=False))

# ---- figure: how often is the same pair called "supported"?
edges = np.linspace(0, 1, 11)
bars = [100 * w[p == 0].sum()] + [100 * w[(p > lo) & (p <= hi) & (p < 1)].sum() for lo, hi in zip(edges[:-1], edges[1:])] + [100 * w[p == 1].sum()]
fig, ax = plt.subplots(figsize=(8.4, 3.6))
ax.bar(range(12), bars, width=0.8, color="#257de0")
for i, x in enumerate(bars):
    ax.text(i, x + 0.8, f"{x:.0f}" if x >= 1 else f"{x:.1f}", ha="center", fontsize=9, color="#191919")
ax.set_xticks(range(12), ["never"] + [f"{int(100 * a)}-{int(100 * b)}%" for a, b in zip(edges[:-1], edges[1:])] + ["always"], fontsize=8.5)
ax.set_xlabel(f"How often the LLM calls the same pair \"supported\" ({N} repeats)")
ax.set_ylabel("% of (edge, PMID) pairs")
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(length=0)
fig.savefig(f"{ROOT}/results/figures/votes.png", dpi=180, bbox_inches="tight", facecolor="white")
