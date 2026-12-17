# LLM PMID Checker on PubTator: Qwen3.8-Flash-Next compared with gpt-oss-120b

December 2026. Both models judged the same (edge, PMID) pairs of the PubTator KGX (release `2026_05_07`) with the same prompt,
title + abstract, and the same synonym lists (Node Normalizer, MeSH, NCBI Gene and Babel). The gpt-oss-120b results are those in
`../gpt-oss-120b/`. All numbers below are in `tables/`.

## Summary

| | gpt-oss-120b | Qwen3.8-Flash-Next |
|---|---|---|
| Supported, whole KGX, one pass | 57.6% | 54.7% (95% CI 54.3 to 55.2) |
| Maybe | 7.1% | 14.6% |
| Not supported | 35.4% | 30.6% |
| Agreement with the 140 Astra 6.3 Max grades (majority of 9) | 87.1% | 87.9% |
| Agreement with the 219 labeled triples | 87.2% | 88.6% |
| Judgments per second on two H200 GPUs | 15.7 | 3.9 |
| Time to judge all 35.4 million pairs | 26 days | 106 days |

Overall the two models are close, but they distribute their verdicts very differently over the predicates. They are about equally accurate
against the blind grades, and Qwen3.8-Flash-Next is four times slower.

## Setup

| | |
|---|---|
| Model | [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8), revision `7fb48d70`; 125B parameters, 6B active, plus a 51B n-gram table kept in CPU memory |
| Serving | vLLM 0.35.0, one copy over both GPUs (tensor and expert parallel), no prefix caching (see `model_profiles/qwen3.8-flash-next-vllm.json`) |
| Sampling | temperature 1.0, top_p 0.95, top_k 20, reasoning effort xhigh: the vendor's defaults. gpt-oss-120b used temperature 0.1 and its default reasoning |
| Pairs | the 67,344 pairs of the main sample once; the 7,000 comparison pairs (1,000 per predicate, which include the 140 graded pairs) nine times |
| Unusable answers | 12 of 125,650, all empty replies; in the two checked, the model was still reasoning when it reached the limit of 16,384 tokens |

Percentages are weighted to the whole KGX by predicate. The 95% CIs cover the sampling of pairs; for differences they are paired.

## Verdicts by predicate

![Figure 1](figures/fig1_base_rates.png)

*Figure 1. Verdicts on the 67,344 pairs, one pass each, weighted to the whole KGX. gpt-oss-120b is the average of its nine passes.
Qwen3.8-Flash-Next says "maybe" twice as often.*

![Figure 2](figures/fig2_supported_by_predicate.png)

*Figure 2. Share of pairs judged supported, by predicate. Qwen3.8-Flash-Next is much stricter on the two correlation predicates
and on `pharmacologically_interacts_with`, and more lenient on `related_to` and `treats_or_applied_or_studied_to_treat`.*

| Predicate | gpt-oss-120b | Qwen3.8-Flash-Next | Difference (95% CI) |
|---|---|---|---|
| related_to | 71.5% | 74.7% | +3.2 (2.5 to 3.8) |
| treats_or_applied_or_studied_to_treat | 56.6% | 61.7% | +5.1 (4.5 to 5.7) |
| physically_interacts_with | 51.9% | 45.4% | -6.5 (-7.2 to -5.9) |
| positively_correlated_with | 44.8% | 20.7% | -24.1 (-24.9 to -23.3) |
| causes | 35.8% | 31.4% | -4.4 (-5.1 to -3.7) |
| negatively_correlated_with | 33.4% | 16.5% | -16.9 (-17.7 to -16.2) |
| pharmacologically_interacts_with | 24.4% | 12.6% | -11.8 |
| **All, weighted** | **57.6%** | **54.7%** | **-2.8 (-3.2 to -2.5)** |

For the correlation predicates, Qwen3.8-Flash-Next mostly moves pairs from "supported" to "maybe": it does not accept "A induces B" or
"A inhibits B" as a demonstrated correlation, which is what the Biolink definition asks for. It also finds both the subject and the object in more
pairs (86.5% against 80.2%, `entities_found.csv`), which is why `related_to` goes up.

## Which model is right?

Neither is clearly better. Against the 140 blind grades by OpenAI Astra 6.3 Max, the two agree with the grader on 87.1% and 87.9% of the pairs,
and each is right on pairs where the other is wrong (8 against 9). Qwen3.8-Flash-Next is more precise (88% of its "yes" verdicts confirmed, against 81%)
and finds fewer of the supported pairs (81% against 89%). The same holds for the 219 labeled triples that ship with the checker (87.2% against 88.6%, p = 0.51).

By predicate (20 graded pairs each, `accuracy_by_predicate.csv`), Astra sides with gpt-oss-120b on the two correlation predicates
(Astra 50% and 40% supported, gpt-oss-120b 40% and 35%, Qwen3.8-Flash-Next 20% and 20%) and with Qwen3.8-Flash-Next on `causes`,
`pharmacologically_interacts_with` and `related_to`. With 20 pairs per predicate this is a hint, not a measurement.

Correcting each model's overall rate with the grades gives 55.6% (CI 44.5 to 66.6) for gpt-oss-120b and 53.1% (CI 44.6 to 61.7) for
Qwen3.8-Flash-Next (`corrected_with_grades.csv`). So the two models do not disagree about how much of PubTator is supported; they disagree about
which predicates it is in.

## Agreement and repeatability

| | Same verdict | Same "supported or not" | Cohen's kappa |
|---|---|---|---|
| Qwen3.8-Flash-Next against gpt-oss-120b, one pass each | 77.3% | 82.9% | 0.59 |
| gpt-oss-120b against itself, two passes | 87.6% | 90.9% | 0.78 |
| Qwen3.8-Flash-Next against itself, two passes | 86.8% | 92.0% | 0.77 |
| The two models, majority of 9 votes each | 79.4% | 84.1% | 0.63 |

The two models differ far more from each other than each differs from itself, so the differences above are not chance. Each is about
as repeatable as the other (`stability.csv`). On 2,087 deliberately wrong triples Qwen3.8-Flash-Next answered "yes" to 0.3%, gpt-oss-120b to 0.1%.

## Recommendation

Qwen3.8-Flash-Next is not more accurate than gpt-oss-120b on this task and is four times slower. It is the stricter judge of the correlation
predicates, which is what the Biolink definitions ask for, and the more generous one for `treats_or_applied_or_studied_to_treat`. If the
checker is used to filter edges, the choice of model changes which edges are kept, mostly for the correlation predicates, without changing how many.

## Reproducing

The verdicts are in `verdicts/qwen3.8-flash-next.parquet`. `python -I scripts/00b_restore_repo_data.py` followed by
`python -I scripts/23_compare_model.py --model qwen3.8-flash-next` regenerates the tables and figures without a GPU.
The runs themselves: `bash scripts/21_run_model.sh qwen3.8-flash-next 8130` with the server of `pubtator/README.md`, section 4.
