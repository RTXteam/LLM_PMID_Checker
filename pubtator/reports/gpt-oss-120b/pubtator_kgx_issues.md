# Issues found in the PubTator KGX

Release `2026_05_07`: 10,798,548 edges and 225,290 nodes, built from the PubTator data of 2026-03-17 with Node Normalizer 2.4.1 and Babel 2025sep1
(from `graph-metadata.json`). "Pairs" are (edge, PMID) pairs, of which the KGX has 36,288,478.
Unless stated otherwise, counts are for the whole KGX. How the support percentages were obtained is described in `pubtator_evaluation.md`.

The most important ones:

1. Re-run the ingest with the current Node Normalizer. This fixes some badly named nodes, but not all of them (section 1).
2. Block the common words that PubTator maps to the wrong gene. Node Normalizer cannot fix these (section 2).
3. Use looser predicates for PubTator's correlations and drug interactions (section 3).
4. Keep PubTator's relation type and the tagged words on the edges (section 4).

What is fine: no dangling edges, no orphan nodes, no duplicate triples, every edge has at least one PMID.

## 1. Nodes whose name is not the concept PubTator tagged

1,140 nodes absorb two or more PubTator concepts; 5,576,862 pairs touch one of them. Many merges are harmless
(a salt and its parent drug), but the ones below are wrong. They were picked by hand from the most used nodes, so the list
is not complete.

**Versions used in this table.** The node names in the KGX come from Node Normalizer 2.4.1 with Babel 2025sep1. The last column is what
**Node Normalizer 2.5.1 with Babel 2026jul22** returns for the same MeSH id. It was queried at `https://nodenormalization-sri.renci.org`
on 2026-12-15 with gene/protein and drug/chemical conflation both on, which is how the ingest pipeline calls it, so this is what re-running the ingest with that version would
give. "Unchanged" means that the newer version still returns the same wrong name.

| PubTator concept (MeSH) | Node name in the KGX (NodeNorm 2.4.1, Babel 2025sep1) | Pairs | NodeNorm 2.5.1, Babel 2026jul22 |
|---|---|---|---|
| Lipopolysaccharides | Lysophosphotidylserine | 291,285 | unchanged |
| Hydrogen Peroxide | Hioxyl | 132,238 | fixed |
| Seizures | visual epilepsy | 88,214 | unchanged |
| Nerve Degeneration | neurodegenerative disease | 66,674 | unchanged |
| Carbon | Graphite | 66,328 | now "Activated charcoal" |
| Vitamin D | Ergocalciferol | 49,266 | unchanged |
| Lupus Erythematosus, Systemic | EXCESS LMW-DNA | 45,295 | fixed |
| Lithium | lithium orotate | 44,817 | now "lithium hydride", still wrong |
| Cholecalciferol | Ergocalciferol | 40,950 | unchanged (correct with drug/chemical conflation off) |
| Renal Insufficiency, Chronic | Chronic uremia | 38,737 | now "chronic renal failure syndrome" |
| Uterine Cervical Neoplasms | cervical polyp | 38,057 | unchanged |
| Charcoal | Graphite | 26,879 | now "Activated charcoal" |
| Vascular Diseases | aneurysm | 26,758 | fixed |
| Bronchial Hyperreactivity | asthma | 26,276 | now "reactive airway disease" |
| Polycystic Ovary Syndrome | Androgen excess | 20,493 | fixed |
| Adenosine Monophosphate | Adenosine | 20,491 | unchanged (correct with drug/chemical conflation off) |
| Stainless Steel | Iron | 20,099 | unchanged |
| Ethylene Glycol | macrogol | 8,466 | now "Polyethylene glycol" |
| trimethyloxamine (TMAO) | Asparagine | 6,983 | unchanged |

Suggestion: re-running with the current Node Normalizer is a must, since it fixes hydrogen peroxide, lupus, vascular diseases and polycystic ovary syndrome, among others.
It does not fix everything. The remaining rows need to be reported to the Babel and Node Normalizer developers. Vitamin D3 and AMP would be correct with
drug/chemical conflation off, but the normalization code (ORION) currently turns both kinds of conflation on or off with the same setting.
More candidates are in `tables/node_label_check.csv` (names that differ from the tagged concept, most of them harmless) and `tables/kgx_merged_concepts.csv`.

## 2. Wrong entity mappings inherited from PubTator

PubTator maps some very common words to the wrong gene or concept. The 14 below account for 226,203 pairs.
They were picked by hand from words behind "entity not mentioned" verdicts, so there are certainly more.

| Word in the text | Usually means | Node in the KGX | PubTator id | Pairs |
|---|---|---|---|---|
| PKC | protein kinase C | PRRT2 | NCBIGene:112476 | 31,771 |
| tyrosine kinase | any tyrosine kinase | TXK | NCBIGene:7294 | 28,244 |
| p53 (mouse) | Trp53 | Trp53-ps (pseudogene) | NCBIGene:22060 | 22,831 |
| COX-2 | PTGS2 | MT-CO2 | NCBIGene:4513 | 21,710 |
| TCR | T-cell receptor | TRBV20OR9-2 | NCBIGene:6962 | 21,167 |
| ER | estrogen receptor | EREG | NCBIGene:2069 | 18,568 |
| IgA | immunoglobulin A | CD79A | NCBIGene:973 | 17,870 |
| GH | growth hormone | GGH | NCBIGene:8836 | 16,643 |
| MET | MET receptor | SLTM | NCBIGene:79811 | 13,647 |
| PAF | platelet-activating factor | PCLAF | NCBIGene:9768 | 9,120 |
| ACE | ACE | AP2B1 | NCBIGene:163 | 8,155 |
| gp120 | HIV envelope protein | ITIH4 | NCBIGene:3700 | 8,136 |
| oedema | edema | Tang Hsi Ryu syndrome | MESH:C536897 | 6,637 |
| GaN | gallium nitride | poly(dG-dA)n.poly(dC-dT)n | MESH:C050366 | 1,704 |

"Usually means" is the usual reading of the abbreviation; the abstracts were not all checked. For COX-2 the text was checked:
of 10,686 PMIDs linked to MT-CO2, 5,428 mention cyclooxygenase or prostaglandin and neither cytochrome oxidase
nor mitochondria. The tagged words come from PubTator's mention files of 2026-11, which are newer than the 2026-03 data in the KGX.

Suggestion: add these ids to `EXCLUDED_ENTITIES` in `pubtator.py` (gene ids have no `NCBIGene:` prefix yet at that point of the code), or drop only the pairs whose tagged word is the
ambiguous one (possible by joining `gene2pubtator3`, `disease2pubtator3` and `chemical2pubtator3`), and tell NCBI.

## 3. Predicates that claim more than the abstracts say

Even if PubTator always got the subject and object right, which it does not, only 73% of the pairs would be supported. This varies a lot by predicate
(Figure 3 in `pubtator_evaluation.md`):

| Predicate | All pairs | Subject and object taken as correct |
|---|---|---|
| related_to | 73% | 90% |
| treats_or_applied_or_studied_to_treat | 58% | 74% |
| physically_interacts_with | 53% | 65% |
| causes | 36% | 54% |
| positively_correlated_with | 46% | 53% |
| negatively_correlated_with | 34% | 39% |
| pharmacologically_interacts_with | 25% | 26% |

**Correlations.** PubTator's `negative_correlate`/`inhibit` and `positive_correlate`/`stimulate` include "A inhibits B" and "A induces B".
The ingest maps them to `biolink:negatively_correlated_with` and `biolink:positively_correlated_with`, which Biolink
defines as a demonstrated statistical correlation. These are 3,667,438 edges, or 34% of the KGX. We also gave the LLM PubTator's own definitions instead of the Biolink ones
(1,000 pairs per predicate, one verdict per pair):

| Predicate | Supported, Biolink definition | Supported, PubTator definition |
|---|---|---|
| negatively_correlated_with | 31% | 56% |
| positively_correlated_with | 39% | 57% |

Suggestion: for these, consider `biolink:affects` with direction qualifiers.

**Drug interactions.** `pharmacologically_interacts_with` has the lowest support of all predicates (25% of the 7,344 pairs). In the independent check by Astra 6.3 Max, 1 of 20 was supported, and 17 were
related in some other way, e.g. cross-resistance between two cancer drugs that were never given together.
Suggestion: map PubTator's `drug_interact` to `biolink:related_to`, or leave it out. It is only 5,725 edges.

## 4. Information lost in the conversion

- **The PubTator relation type is not kept.** `inhibit` and `negative_correlate` (likewise `stimulate` and
  `positive_correlate`) become one predicate, and nothing on the edge says which it was. An `original_predicate` would fix this.
- **Only one original subject and object are kept.** When two PubTator concepts are merged into one node, the edge
  still has a single `original_subject` / `original_object`, so it is not visible which PMID came from which concept.
- **The tagged words are not kept.** PubTator publishes them per PMID and concept. They would make edges much easier
  to check. When the LLM was told the tagged words, it confirmed 64% of the pairs instead of 59% (same 7,000 pairs).

## 5. Smaller points

| Check | Count |
|---|---|
| Self-loops (subject = object), always two different PubTator concepts merged into one node | 317 edges |
| Symmetric predicates stored in both directions (A-B and B-A) as separate edges | 8,446 edge pairs |
| The same two nodes positively AND negatively correlated, citing the same PMID | 423 (pair, PMID) |
| Nodes named only by a number, e.g. NCBIGene:3497 is named "3497" (it is IGHE) | 95 nodes, 45,333 pairs |
| Nodes with repeated entries in `equivalent_identifiers` | 2,146 nodes |
| `treats_or_applied_or_studied_to_treat` edges whose subject is not a ChemicalEntity (mostly proteins) | 53,890 edges |
| `causes` edges whose subject is not a ChemicalEntity (mostly proteins) | 32,541 edges |
| Cited PMIDs not in PubMed (bulk files up to 2026-11-03) / deleted from PubMed | 8,065 / 386 PMIDs |
| Edges with no PMID that resolves in PubMed | 9,525 edges |
| Edges for which no cited PMID has an abstract | 149,136 edges |
