"""Draw the report figure from results/tables (no numbers are computed here).

Output: results/figures/support_by_predicate.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, GRAY, RED, INK, MUTED = "#257de0", "#d4d4d4", "#ec4647", "#191919", "#666666"
NAMES = {"biolink:related_to": "related to", "biolink:negatively_correlated_with": "negatively correlated with",
         "biolink:positively_correlated_with": "positively correlated with", "biolink:causes": "causes",
         "biolink:treats_or_applied_or_studied_to_treat": "treats (or applied / studied to)",
         "biolink:physically_interacts_with": "physically interacts with",
         "biolink:pharmacologically_interacts_with": "pharmacologically interacts with",
         "ALL (weighted)": "All edges (weighted)"}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "ytick.color": INK,
                     "xtick.color": MUTED, "font.family": "DejaVu Sans"})

pair = pd.read_csv(f"{ROOT}/results/tables/pair_support_by_predicate.csv").set_index("predicate")
edge = pd.read_csv(f"{ROOT}/results/tables/edge_support_by_predicate.csv").set_index("predicate")
total = "ALL (weighted)"
order = [total] + pair.drop(total).sort_values("yes", ascending=False).index.tolist()
ypos = [0] + [i + 0.6 for i in range(1, len(order))]

fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True, gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.06})
left = pd.Series(0.0, index=order)
for col, color, label in [("yes", BLUE, "supported"), ("maybe", GRAY, "maybe"), ("no", RED, "not supported")]:
    v = pair.loc[order, col]
    a.barh(ypos, v, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5, label=label)
    for y, l, x in zip(ypos, left, v):
        if x >= 6:
            a.text(l + x / 2, y, f"{x:.0f}", ha="center", va="center", color=INK if color == GRAY else "white")
    left += v
a.set_title("Cited abstracts: does this abstract support the edge?", loc="left", fontsize=11, pad=30)
a.set_xlabel("% of (edge, PMID) pairs")
a.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, frameon=False, handlelength=1, fontsize=9.5)
a.set_yticks(ypos, [NAMES[p] for p in order])
a.get_yticklabels()[0].set_fontweight("bold")

v = edge.loc[order]
err = [v.any_yes - v.any_yes_lo, v.any_yes_hi - v.any_yes]
b.barh(ypos, v.any_yes, height=0.62, color=BLUE)
b.errorbar(v.any_yes, ypos, xerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
for y, x, hi in zip(ypos, v.any_yes, v.any_yes_hi):
    b.text(hi + 1.5, y, f"{x:.0f}", va="center")
b.set_title("Edges: is there at least one supporting abstract?", loc="left", fontsize=11, pad=30)
b.set_xlabel("% of edges (bars: 95% CI)")
for ax in (a, b):
    ax.set_xlim(0, 100)
    ax.invert_yaxis() if ax is a else None
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
b.set_axisbelow(True)
b.xaxis.grid(True, color="#eeeeee")
os.makedirs(f"{ROOT}/results/figures", exist_ok=True)
fig.savefig(f"{ROOT}/results/figures/support_by_predicate.png", dpi=180, bbox_inches="tight", facecolor="white")
