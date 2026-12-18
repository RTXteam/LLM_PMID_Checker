# LLM PMID Checker on PubTator: Qwen3.8-27B compared with gpt-oss-120b

December 2026. Both models judged the same (edge, PMID) pairs of the PubTator KGX (release `2026_05_07`) with the same prompt,
title + abstract, and the same synonym lists (Node Normalizer, MeSH, NCBI Gene and Babel). The gpt-oss-120b results are those in
`../gpt-oss-120b/`. All numbers below are in `tables/`.

## Summary

| | gpt-oss-120b | Qwen3.8-27B |
|---|---|---|
| Supported, whole KGX, one pass | 57.6% | 51.6% (95% CI 51.1 to 52.1) |
| Maybe | 7.1% | 15.8% |
| Not supported | 35.4% | 32.6% |
| Agreement with the 140 Astra 6.3 Max grades (majority of 7) | 87.1% | 84.3% |
| Agreement with the 219 labeled triples | 87.2% | 86.3% |
| Judgments per second on two H200 GPUs | 15.7 | 1.9 |
| Time to judge all 35.4 million pairs | 26 days | 211 days |

Qwen3.8-27B is the strictest judge of the three tested (gpt-oss-120b, Qwen3.8-Flash-Next, Qwen3.8-27B) and the slowest, about
eight times slower than gpt-oss-120b. It is slightly less accurate against the blind grades and much more conservative, almost never
accepting a correlation edge.

## Setup

| | |
|---|---|
| Model | [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8), revision `c3a462cc`; 27B dense, hybrid attention |
| Serving | vLLM 0.35.0, one copy per H200 GPU, no prefix caching (`model_profiles/qwen3.8-27b-vllm.json`) |
| Sampling | temperature 1.0, top_p 0.95, top_k 20, reasoning effort xhigh (the vendor's defaults). gpt-oss-120b used temperature 0.1 |
| Pairs | the 67,344 pairs of the main sample once; the 7,000 comparison pairs (which include the 140 graded pairs) seven times |
| Votes | majority of 7 for both models in the majority and stability tables (the 27B run collected 8 repeats; 7, an odd count, is used) |
| Unusable answers | 11 empty replies out of 118,650 (the model was still reasoning at the 16,384-token limit) |

Percentages are weighted to the whole KGX by predicate. The 95% CIs cover the sampling of pairs; for differences they are paired.

## Verdicts by predicate

![Figure 1](figures/fig1_base_rates.png)

*Figure 1. Verdicts on the 67,344 pairs, one pass each, weighted to the whole KGX. Qwen3.8-27B says "maybe" more than twice as often.*

![Figure 2](figures/fig2_supported_by_predicate.png)

*Figure 2. Share of pairs judged supported, by predicate. Qwen3.8-27B is close to gpt-oss-120b on `related_to` and
`treats_or_applied_or_studied_to_treat`, but far stricter on the two correlation predicates and `pharmacologically_interacts_with`.*

| Predicate | gpt-oss-120b | Qwen3.8-27B | Difference (95% CI) |
|---|---|---|---|
| related_to | 71.5% | 73.7% | +2.2 (1.5 to 2.8) |
| treats_or_applied_or_studied_to_treat | 56.6% | 58.7% | +2.2 (1.5 to 2.8) |
| physically_interacts_with | 51.9% | 44.2% | -7.7 (-8.4 to -7.1) |
| positively_correlated_with | 44.8% | 12.0% | -32.8 (-33.6 to -31.9) |
| causes | 35.8% | 31.6% | -4.2 (-4.9 to -3.5) |
| negatively_correlated_with | 33.4% | 7.7% | -25.8 (-26.5 to -25.0) |
| pharmacologically_interacts_with | 24.4% | 11.4% | -13.0 |
| **All, weighted** | **57.6%** | **51.6%** | **-6.0 (-6.3 to -5.6)** |

For the correlation predicates Qwen3.8-27B accepts almost nothing: it reads "demonstrated statistical correlation" strictly and
rejects "A induces B" or "A inhibits B". It finds both the subject and the object in more pairs than gpt-oss-120b (86.8% against 80.2%,
`entities_found.csv`), so when it rejects a correlation it is a judgment about the relation, not a missed entity.

## Which model is right?

Not Qwen3.8-27B's extreme strictness, on this evidence. Against the 140 blind grades by OpenAI Astra 6.3 Max, Qwen3.8-27B agrees with
the grader on 84.3% of the pairs, against 87.1% for gpt-oss-120b (overlapping CIs, but the point estimate is lower). It is more precise
(88.9% of its "yes" verdicts confirmed, against 81.0%) but finds far fewer of the supported pairs (70.2% against 89.5%): it misses real support.
The 219 labeled triples give 86.3% against 87.2%.

By predicate (20 graded pairs each, `accuracy_by_predicate.csv`), the grader supports the correlation edges far more often than
Qwen3.8-27B does: for `negatively_correlated_with` Astra supports 50% and gpt-oss 40%, but Qwen3.8-27B only 10%; for
`positively_correlated_with` Astra 40%, gpt-oss 35%, Qwen3.8-27B 15%. So Qwen3.8-27B's low correlation rates look like over-rejection.

Correcting each model's overall rate with the grades gives 55.6% (CI 44.5 to 66.6) for gpt-oss-120b and 55.7% (CI 45.5 to 65.9) for
Qwen3.8-27B (`corrected_with_grades.csv`): the two agree on how much of PubTator is supported, once their biases are removed.

## Agreement and repeatability

| | Same verdict | Same "supported or not" | Cohen's kappa |
|---|---|---|---|
| Qwen3.8-27B against gpt-oss-120b, one pass each | 75.7% | 81.3% | 0.56 |
| gpt-oss-120b against itself, two passes | 87.6% | 90.9% | 0.78 |
| Qwen3.8-27B against itself, two passes | 87.4% | 93.1% | 0.79 |
| The two models, majority of 7 votes each | 77.5% | 81.7% | 0.59 |

The two models differ far more from each other than each differs from itself, so the differences above are real. On 2,087 deliberately
wrong triples Qwen3.8-27B answered "yes" to 0.2%, gpt-oss-120b to 0.1%.

## Recommendation

Do not switch to Qwen3.8-27B for this task. It is no more accurate than gpt-oss-120b against the blind grades, it is eight times slower
(211 days to judge the whole KGX, against 26), and its near-total rejection of correlation edges disagrees with the human-checked grades.
If a stricter judge of the correlation predicates were wanted, Qwen3.8-Flash-Next (see `../qwen3.8-flash-next/`) is a milder version of the
same tendency at half the cost; but neither Qwen model improves on gpt-oss-120b overall.

## Reproducing

The verdicts are in `verdicts/qwen3.8-27b.parquet`. `python -I scripts/00b_restore_repo_data.py` followed by
`python -I scripts/23_compare_model.py --model qwen3.8-27b --votes 7` regenerates the tables and figures without a GPU.
The runs themselves: `bash scripts/21_run_model.sh qwen3.8-27b "8120 8121"` with the servers of `pubtator/README.md`, section 4.
