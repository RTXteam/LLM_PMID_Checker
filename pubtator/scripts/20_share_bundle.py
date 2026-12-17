"""Figures and tables for the bundle shared with the Translator Data Ingest group, and the zip file.
The two markdown files in the bundle are written by hand from the same tables.

Output: reports/gpt-oss-120b/{figures,tables}/ and share/pubtator_evaluation_gpt-oss-120b.zip
SemMedDB percentages are those published in the LLM_PMID_Checker README (release semmeddb-v1.0).
"""
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, TAB = f"{ROOT}/reports/gpt-oss-120b/figures", f"{ROOT}/results/tables"
os.makedirs(OUT, exist_ok=True)
BLUE, GRAY, RED, LIGHT, INK, MUTED = "#257de0", "#d4d4d4", "#ec4647", "#9cc5f2", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "ytick.color": INK, "xtick.color": MUTED, "font.family": "DejaVu Sans"})
SHORT = {"treats_or_applied_or_studied_to_treat": "treats_or_applied_or_\nstudied_to_treat"}


def finish(fig, ax, name, xlabel):
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    fig.savefig(f"{OUT}/{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def stacked(ax, y, values):
    left = 0
    for x, color, label in zip(values, (BLUE, GRAY, RED), ("supported", "maybe", "not supported")):
        ax.barh(y, x, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5, label=label if y == 0 else None)
        if x >= 5.5:
            ax.text(left + x / 2, y, f"{x:.0f}", ha="center", va="center", color=INK if color == GRAY else "white")
        left += x


v = pd.read_csv(f"{TAB}/votes_single_vs_majority.csv")
v = v[v.input == v.input.iloc[0]].set_index("predicate")
order = ["ALL (weighted)"] + v.drop("ALL (weighted)").sort_values("yes_majority", ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(8.2, 4.6))
pos = [0] + [i + 0.5 for i in range(1, len(order))]
for y, p in zip(pos, order):
    stacked(ax, y, v.loc[p, ["yes_majority", "maybe_majority", "no_majority"]])
ax.set_yticks(pos, ["All predicates"] + [SHORT.get(p, p) for p in order[1:]])
ax.get_yticklabels()[0].set_fontweight("bold")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, handlelength=1)
finish(fig, ax, "fig1_support_by_predicate", "% of (edge, PMID) pairs")

s = pd.read_csv(f"{TAB}/synonym_ladder.csv").iloc[0]
a = v.loc["ALL (weighted)"]
fig, ax = plt.subplots(figsize=(8.2, 2.5))
rows = [("SemMedDB\n(original setup)", (60.4, 4.2, 35.4)), ("PubTator\n(same setup)", (s.yes, s.maybe, s.no)),
        ("PubTator (more synonyms,\nmajority of 9 votes)", (a.yes_majority, a.maybe_majority, a.no_majority))]
for y, (_, x) in enumerate(rows):
    stacked(ax, y, x)
ax.set_yticks(range(3), [r[0] for r in rows])
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, handlelength=1)
finish(fig, ax, "fig2_pubtator_vs_semmeddb", "% of (edge, PMID) pairs")

t = pd.read_csv(f"{TAB}/predicate_only.csv").set_index("predicate")
order = ["ALL (weighted)"] + t.drop("ALL (weighted)").sort_values("entities_accepted", ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(8.2, 4.6))
for y, p in zip(pos, order):
    x0, x1 = t.loc[p, "all_pairs"], t.loc[p, "entities_accepted"]
    ax.plot([x0, x1], [y, y], color="#cccccc", lw=2, zorder=1)
    ax.scatter(x0, y, s=75, color=LIGHT, zorder=2, label="all pairs" if y == 0 else None)
    ax.scatter(x1, y, s=75, color=BLUE, zorder=2, label="subject and object taken as correct (only the predicate can be wrong)" if y == 0 else None)
    ax.text(x0 - 2, y, f"{x0:.0f}", ha="right", va="center", color=MUTED)
    ax.text(x1 + 2, y, f"{x1:.0f}", ha="left", va="center")
ax.set_yticks(pos, ["All predicates"] + [SHORT.get(p, p) for p in order[1:]])
ax.get_yticklabels()[0].set_fontweight("bold")
ax.xaxis.grid(True, color="#eeeeee")
ax.set_axisbelow(True)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.2)
finish(fig, ax, "fig3_entities_vs_predicates", "% supported")

e = pd.read_csv(f"{TAB}/edge_support_by_n_abstracts.csv")
fig, ax = plt.subplots(figsize=(8.2, 2.9))
ax.barh(range(len(e)), e.any_yes, height=0.62, color=BLUE)
ax.errorbar(e.any_yes, range(len(e)), xerr=[e.any_yes - e.any_yes_lo, e.any_yes_hi - e.any_yes], fmt="none", ecolor=INK, elinewidth=1, capsize=2)
for y, (x, hi) in enumerate(zip(e.any_yes, e.any_yes_hi)):
    ax.text(hi + 1.5, y, f"{x:.0f}", va="center")
ax.set_yticks(range(len(e)), [f"{n} ({k:.0f}% of edges)" for n, k in zip(e.abstracts_per_edge, e.share_of_kg_edges)])
ax.set_ylabel("abstracts cited by the edge")
finish(fig, ax, "fig4_support_by_number_of_abstracts", "% of edges with at least one supporting abstract")

os.makedirs(f"{OUT}/../tables", exist_ok=True)
for name in ("kgx_merged_concepts", "node_label_check", "pubtator_wrong_mappings", "tagged_words_not_mentioned", "kgx_audit", "predicate_only", "votes_single_vs_majority"):
    shutil.copy(f"{TAB}/{name}.csv", f"{OUT}/../tables/")
m = pd.read_csv(f"{TAB}/kgx_mislabeled_nodes.csv").rename(columns={
    "kg_name": "kgx_name_nodenorm_2.4.1_babel_2025sep1", "today_with_drug_chemical_conflation": "nodenorm_2.5.1_babel_2026jul22_pipeline_settings",
    "today": "nodenorm_2.5.1_babel_2026jul22_drug_chemical_conflation_off"})
m.to_csv(f"{OUT}/../tables/kgx_mislabeled_nodes.csv", index=False)
os.makedirs(f"{ROOT}/share", exist_ok=True)
shutil.make_archive(f"{ROOT}/share/pubtator_evaluation_gpt-oss-120b", "zip", f"{ROOT}/reports", "gpt-oss-120b")
