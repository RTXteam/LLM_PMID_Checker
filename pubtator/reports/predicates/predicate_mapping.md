# PubTator KGX: would other predicates be better supported by the abstracts?

December 2026. Requested by Matt Brush. Same PubTator KGX release (`2026_05_07`), LLM (gpt-oss-120b) and settings (title + abstract,
fullest synonym list) as `../gpt-oss-120b/`. All numbers are in `tables/`.

## Answers

| Predicates used for the PubTator edges | Supported, whole KGX (95% CI) | Same, pairs where both entities were found |
|---|---|---|
| Current mapping (translator-ingests `pubtator/mappings.py`) | 57.1% (56.1 to 58.1) | 71.7% |
| PubTator's own relation types, with PubTator's definitions | 61.4% (60.4 to 62.4) | 74.5% |
| Proposed Biolink mapping (table below) | 63.0% (62.0 to 64.0) | 78.4% |
| `biolink:related_to` for everything (ceiling) | 71.4% (70.5 to 72.4) | 87.7% |

1. **With PubTator's own predicates, 4.3 points more pairs are supported** (61.4% against 57.1%). Nearly all of the gain is in the two
   correlation types; for `treat`, `inhibit` and `drug_interact` PubTator's own terms do worse than the current Biolink ones.
2. **Other Biolink predicates would raise the rate by about 6 points** (63.0%), and by 6.7 points when only the predicate can be
   wrong (pairs where the LLM found both entities: 78.4% against 71.7%). The right column is the "best case" for the predicates on their own.

## What was done

- **Relation types recovered.** The KGX does not keep PubTator's relation type, and the ingest maps two types each to
  `negatively_correlated_with` (`negative_correlate`, `inhibit`) and `positively_correlated_with` (`positive_correlate`, `stimulate`).
  Joining the KGX with PubTator's relation file on PMID, original subject and object, and the mapped predicate recovers the type for 96.9% of all
  (edge, PMID) pairs (`tables/relation_types.csv`). The file is PubTator's release of 2026-11; the KGX used 2026-03.
- **Pairs.** For each relation type, 2,500 random pairs with an abstract from the main sample of the gpt-oss-120b report (all 1,254 for `inhibit`,
  all 1,772 for `stimulate`): 20,526 pairs.
- **Candidate predicates.** Every pair was judged once under each candidate for its relation type (114,300 judgments):
  the current Biolink predicate; PubTator's own relation type, defined with PubTator's own text (PubTator3 tutorial, Table 2, verbatim);
  Biolink 4.4.3 predicates whose domain and range fit the relation's entity types, with their Biolink definitions; and
  `related_to`. "Increases / decreases activity or abundance of" stands for `biolink:affects` with object aspect
  `activity_or_abundance` and an object direction qualifier; its definition was put together from the Biolink texts of these terms.
- **Weights.** Within a relation type the rates are those of the sample. Whole-KGX rates weight the relation types by their numbers of pairs;
  `associate` alone is 48% of all pairs.
- **Check.** Judged under the current predicate, these pairs are supported 45.3% of the time, against 45.6% in the nine stored gpt-oss-120b passes
  on the same pairs, so the new run is comparable with the earlier report.

![Figure 1](figures/predicates.png)

*Figure 1. Share of pairs supported under each candidate predicate, by PubTator relation type (sorted by number of pairs).
Black: current mapping. Square: PubTator's own relation type. The weakest predicate, `related_to`, always does best; the question is
how much more specific a predicate can be while still being supported.*

## By relation type

Share supported (one pass). In brackets: change against the current mapping, in percentage points, all paired differences with 95% CI below 2.8 points
(`tables/predicates_by_arm.csv`). "Found" is the share among pairs where the LLM found both entities.

| Relation type (share of pairs) | Current | PubTator's own | Best other Biolink predicate | `related_to` |
|---|---|---|---|---|
| associate (47.7%) | `related_to` 70.6% | 71.2% (+0.5) | `condition_associated_with_gene` 65.8% (disease-gene pairs only) | = current |
| treat (18.5%) | `treats_or_applied_or_studied_to_treat` 57.4% | 48.4% (-9.0) | `studied_to_treat` 50.0% (-7.4); `treats` 28.4% (-29.1) | 64.8% |
| negative_correlate (11.2%) | `negatively_correlated_with` 31.7% | 61.3% (+29.6) | `associated_with` 50.1% (+18.4); decreases activity or abundance of 45.9% (+14.2) | 84.1% |
| positive_correlate (9.5%) | `positively_correlated_with` 42.2% | 64.2% (+22.0) | `associated_with` 63.2% (+21.0); increases activity or abundance of 43.6% (+1.4) | 85.7% |
| cause (8.5%) | `causes` 35.2% | 38.8% (+3.6) | `associated_with_increased_likelihood_of` 46.2% (+11.0); `contributes_to` 43.7% (+8.5) | 58.1% |
| stimulate (2.1%) | `positively_correlated_with` 53.4% | 54.7% (+1.2) | `condition_associated_with_gene` 67.2% (+13.7) | 68.1% |
| inhibit (1.6%) | `negatively_correlated_with` 38.3% | 34.0% (-4.2) | `condition_associated_with_gene` 67.9% (+29.7) | 70.3% |
| interact (0.7%) | `physically_interacts_with` 52.1% | 57.5% (+5.4) | `interacts_with` 67.6% (+15.5) | 77.8% |
| drug_interact (<0.1%) | `pharmacologically_interacts_with` 25.2% | 16.8% (-8.3) | `interacts_with` 84.8% (+59.6) | 94.0% |

`correlated_with` does much worse than the directional correlation predicates (6.5% and 12.5%): the LLM reads its definition
("demonstrated using a correlation analysis method") as asking for an actual statistical analysis.

## What to change first

Ranked by how many KGX (edge, PMID) pairs would move to "supported" (`tables/predicates_priority.csv`):

| Priority | Relation type | Map to | Change | Pairs gained in the KGX |
|---|---|---|---|---|
| 1 | negative_correlate | `associated_with` (or a new predicate, see below) | +18.4 | about 708,000 |
| 2 | positive_correlate | `associated_with` (or a new predicate) | +21.0 | about 687,000 |
| 3 | cause | `associated_with_increased_likelihood_of` or `contributes_to` | +11.0 / +8.5 | about 322,000 / 247,000 |
| 4 | inhibit | `condition_associated_with_gene` | +29.7 | about 167,000 |
| 5 | stimulate | `condition_associated_with_gene` | +13.7 | about 99,000 |
| 6 | interact | `interacts_with` | +15.5 | about 39,000 |
| 7 | drug_interact | `interacts_with` | +59.6 | about 4,000 |
| keep | associate, treat | current predicates are already the best supported informative choice | | |

**A new Biolink term would help most for the correlations.** PubTator's own definitions of `negative_correlate` and `positive_correlate`
("the status of the two entities tends to be opposite" / "to increase (or decrease) as the other increases") are supported far more often (61%, 64%)
than any Biolink predicate except `related_to`. They describe two things changing together in the same or opposite direction, from any kind of
evidence, without the statistical correlation that the Biolink definitions require, and without the directionality of a qualified `affects`.
Biolink has no predicate for that today; something like "positively / negatively associated with" would capture it and keep the sign, which
`associated_with` loses. The qualified `affects` (increases / decreases activity or abundance) is the closest existing directional option:
it works for `negative_correlate` (+14.2) but hardly for `positive_correlate` (+1.4), and it does worse than the current mapping for the disease-gene
types `inhibit` and `stimulate`.

For `inhibit` and `stimulate` (all disease-gene pairs), the sign does not hold up: "the disease decreases / increases the gene" is supported less
often than a plain gene-disease association. `condition_associated_with_gene` (or its canonical inverse `gene_associated_with_condition`) fits these much better.

## Caveats

- Weaker predicates are easier to support, so a higher yes rate is not by itself better; the ranking above leaves out `related_to` for that reason.
  The proposed mapping was chosen on the same pairs it is scored on, which makes it slightly optimistic.
- One pass per pair, by one LLM. In the earlier reports one pass and a majority of nine votes differed by about 1 point overall, and
  Qwen3.8-Flash-Next judged the correlation predicates much more strictly than gpt-oss-120b.
- 3.1% of the KGX pairs could not be linked to a relation type and are not included; PubTator's relation file is a later release than the KGX.
- `biolink:pharmacologically_interacts_with` does not exist in Biolink 4.3.7, the version declared in the KGX metadata; it first appears in 4.4.0.
