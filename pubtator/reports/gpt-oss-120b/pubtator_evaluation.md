# How well do PubMed abstracts support the PubTator KGX edges?

David Koslicki, December 2026. The analysis was carried out with Claude Code (Opus 5.5). Evaluated: the PubTator KGX release `2026_05_07` (PubTator data of 2026-03-17).
Problems found along the way, with suggested fixes, are in `pubtator_kgx_issues.md`.

## Summary

| Question | Answer |
|---|---|
| How often does a cited abstract support its edge? | 59% of (edge, PMID) pairs; another 6% maybe, 35% no |
| Uncertainty from judging a random sample | +-0.5 percentage points overall, about +-1 per predicate (95% CI) |
| How does SemMedDB do? | 60%, against 48% for PubTator when both are evaluated with the same setup |
| What if PubTator always got the subject and object right? | 73%. The rest is the predicate |

## What was done

The KGX has 10.8 million edges, which makes 35.4 million (edge, PMID) pairs where the article has an abstract. We took a random
sample of 67,344 pairs: 10,000 for each predicate, and all 7,344 for `pharmacologically_interacts_with`. For each pair an LLM
(gpt-oss-120b, run with the [LLM PMID Checker](https://github.com/RTXteam/LLM_PMID_Checker)) was given

- the title and abstract,
- the subject and object with their category, description and synonyms,
- the predicate with its Biolink definition,

and was asked if the abstract supports the triple: yes, no, or maybe (indirect or ambiguous evidence). A yes has to come with
sentences quoted from the abstract. Every pair was judged nine times and the most frequent verdict was used.
Overall percentages are weighted by how many pairs each predicate has in the full KGX.

Synonyms matter a lot for this, since the LLM will say no if it cannot recognize an entity. We used all names from Node Normalizer, Babel
(through the Name Resolver), MeSH and NCBI Gene. With Node Normalizer labels alone, about 8 percentage points fewer pairs are supported.

## Results by predicate

![Figure 1](figures/fig1_support_by_predicate.png)

*Figure 1. Share of (edge, PMID) pairs whose abstract supports the edge. `related_to` does best, as expected for a predicate that
asks for very little, and it makes up almost half of the pairs.*

## Comparison with SemMedDB

We previously ran the same checker on all of SemMedDB, with fewer synonyms, without titles, and with one verdict per pair. To compare, 7,000 of the
PubTator pairs were evaluated in exactly that way.

![Figure 2](figures/fig2_pubtator_vs_semmeddb.png)

*Figure 2. With the same setup, 48% of PubTator pairs are supported (95% CI 46 to 50) against 60% for SemMedDB. The bottom bar is the main
result of this report. SemMedDB has not been re-run with the additional synonyms and would probably improve as well, so the top and bottom bars should
not be compared. The two resources also use different predicates.*

## Entities or predicates?

Both. In 20% of the pairs the LLM does not find the subject, the object, or either of them in the text. To look at the predicates on their own, we can take the best
case and assume that PubTator always got the subject and object right. It did not, but this shows what would be left to fix.

![Figure 3](figures/fig3_entities_vs_predicates.png)

*Figure 3. Support for all pairs, and for the pairs where the LLM finds both the subject and the object, so that only the predicate can be wrong.*

| Predicate | All pairs | Subject and object taken as correct |
|---|---|---|
| related_to | 73% | 90% |
| treats_or_applied_or_studied_to_treat | 58% | 74% |
| physically_interacts_with | 53% | 65% |
| causes | 36% | 54% |
| positively_correlated_with | 46% | 53% |
| negatively_correlated_with | 34% | 39% |
| pharmacologically_interacts_with | 25% | 26% |
| **All** | **59%** | **73%** |

So for `related_to` the problem is almost entirely the entities, while for the correlation predicates and `pharmacologically_interacts_with` most of it is the predicate.

A second way to take PubTator at its word is to tell the LLM exactly which words PubTator tagged as the subject and object in each abstract. Support is then
64% (7,000 pairs). This is lower than 73% because the LLM still rejects some of the tagged words, e.g. "PKC" for the gene PRRT2.

## Number of supporting publications

![Figure 4](figures/fig4_support_by_number_of_abstracts.png)

*Figure 4. Share of edges with at least one supporting abstract, by how many abstracts the edge cites (28,000 edges, at most 25 abstracts judged per edge,
one verdict each and a shorter synonym list). Overall it is 55%. 70% of the edges cite a single abstract, and fewer than half of those are supported,
so the number of publications is useful for ranking or filtering.*

## Can we trust the LLM?

- **Independent check.** OpenAI's Astra 6.3 Max judged 140 of the pairs (20 per predicate) without seeing the verdicts of gpt-oss. The two agree on 87% (95% CI 81 to 92) on whether a pair is
  supported. DK graded about 20 of the 140 before that, also without seeing any verdicts, and Astra gave the same verdict on all of them.
- **Reasons.** Of the 72 pairs that Astra graded no, 40 were "related, but not in this way" and 18 were a wrong concept or gene.
- **Repeatability.** Judging everything nine times moved the overall percentage by only 0.3 points between passes. About 15% of the individual pairs
  are close calls that change from one pass to the next, so a single verdict should not be used to remove an edge.

## Limitations

- "Not supported" means that the title and abstract do not state the triple. The triple may still be true, or be supported in the full text.
- The +-0.5 points cover the sampling only. The LLM makes mistakes too. Correcting the overall number with the 140 Astra grades gives 57%, with a much wider 95% CI of 46 to 68%.
- 2.5% of the (edge, PMID) pairs have no abstract and were not evaluated.

## Files

| File | Content |
|---|---|
| `pubtator_kgx_issues.md` | Problems in the KGX and suggested fixes |
| `tables/kgx_mislabeled_nodes.csv` | Section 1 of the issues: node names in the KGX against the current Node Normalizer |
| `tables/node_label_check.csv` | The 5,000 most used nodes whose name is not a term of the tagged concept, for review |
| `tables/kgx_merged_concepts.csv` | All nodes that merge two or more PubTator concepts |
| `tables/pubtator_wrong_mappings.csv` | Section 2 of the issues: common words mapped to the wrong concept |
| `tables/tagged_words_not_mentioned.csv` | Words PubTator tagged where the LLM did not find the entity, to look for more wrong mappings |
| `tables/kgx_audit.csv` | All counts from the structural checks |
| `tables/votes_single_vs_majority.csv`, `tables/predicate_only.csv` | Numbers behind Figures 1 and 3 |
