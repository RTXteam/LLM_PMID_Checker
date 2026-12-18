# PubTator evaluation

How often do PubMed abstracts support the edges of the NCATS Translator KGX ingest of PubTator 3 (release `2026_05_07`)?
This folder has the code, the sampled edges, the LLM verdicts and the reports. All commands are run from this folder.

| Path | Content |
|---|---|
| `reports/gpt-oss-120b/` | Evaluation report, list of problems in the KGX, figures |
| `sample/pairs.parquet` | The 122,961 judged (edge, PMID) pairs. `in_compare` marks the 7,000 pairs judged by every model, `in_pairs` the 67,344 pairs of the main sample, `in_edges` the edge sample, `blind_item` the 140 graded pairs |
| `sample/control.parquet` | 2,087 deliberately wrong triples |
| `sample/entities.parquet`, `sample/names.parquet` | Names, descriptions and synonym lists as given to the LLM (Node Normalizer 2.5.1, Name Resolver 1.7.0, both Babel 2026jul22; MeSH 2026; NCBI Gene of 2026-12-15) |
| `sample/abstracts.parquet` | Checksums of the abstracts that were judged. The texts are not included (copyright) |
| `grades/astra_6.3_max.csv` | Blind grades of 140 pairs by OpenAI Astra 6.3 Max. David Koslicki graded about 20 of them by hand first; Astra did not see those grades and agreed on all of them |
| `verdicts/` | About 1 million LLM verdicts, without the LLM's written reasoning |
| `results/tables/`, `results/numbers.json` | All numbers used in the reports |
| `scripts/` | Numbered steps; each file says at the top what it reads and writes |

`pairs.parquet` and the samples were drawn with fixed seeds (`scripts/08_draw_samples.py`, `scripts/08b_draw_controls.py`).

## 1. Reproduce the numbers from the stored verdicts

Needs Python 3.12 with `duckdb pandas pyarrow scikit-learn matplotlib openpyxl`; no GPU and no downloads. Takes a few minutes.

```bash
python -I scripts/00b_restore_repo_data.py   # unpack sample/ and verdicts/ into data/ and results/
python -I scripts/10_analyze.py              # main tables
python -I scripts/18_analyze_votes.py        # majority vote against a single pass
python -I scripts/19_predicate_only.py       # support if subject and object are taken as correct
python -I scripts/16_score_grades.py         # agreement with the blind grades
git diff --stat results/tables               # no differences expected
```

## 2. Judge the same pairs again

Needs Linux, conda and two NVIDIA GPUs with at least 80 GB each. The abstracts are fetched again from PubMed and compared with the stored checksums.

```bash
bash scripts/00_make_env.sh                  # conda env in ./env, versions from requirements.lock.txt
source env.sh                                # activates it and keeps all caches in this folder
python -I scripts/00b_restore_repo_data.py
python -I scripts/02b_fetch_sample_abstracts.py --what pairs
bash scripts/03_get_models.sh
bash scripts/start_vllm.sh gpt-oss-120b-vllm 0 8120
bash scripts/start_vllm.sh gpt-oss-120b-vllm 1 8121
mv results/judgments results/judgments_stored    # otherwise the stored verdicts count as finished
bash scripts/17_run_votes.sh                 # 816,000 judgments, about 15 h on two H200 GPUs, resumable
```

vLLM is not deterministic at this batch size, so single verdicts will differ; the report quantifies by how much.

## 3. Start from the KGX

Put `edges.jsonl` and `nodes.jsonl` of the release in `data/` and an NCBI API key in `NCBI_key.txt`.
This downloads PubMed (72 GB), MeSH, NCBI Gene and the PubTator annotations, and asks the Node Normalizer and Name Resolver again, whose answers change over time.

```bash
bash scripts/01_get_pubmed.sh                # or PUBMED_MIRROR=/path/to/mirror
python -I scripts/02_parse_pubmed.py
python -I scripts/04_build_pairs.py
bash scripts/05_get_names.sh; bash scripts/05b_get_vocabularies.sh; bash scripts/05e_get_pubtator_mentions.sh
python -I scripts/05c_build_names.py; python -I scripts/05d_get_babel_names.py
bash scripts/06_judge_check_setup.sh; python -I scripts/06c_judge_check_babel_names.py
python -I scripts/08_draw_samples.py; python -I scripts/08b_draw_controls.py
bash scripts/start_vllm.sh gpt-oss-120b-vllm 0 8120; bash scripts/start_vllm.sh gpt-oss-20b-vllm 1 8020
bash scripts/06b_judge_check.sh
bash scripts/09b_run_all_judgments.sh        # main run and comparisons, about 3 h
python -I scripts/14_pubtator_mentions.py
bash scripts/09c_run_synonym_tests.sh        # synonym and definition experiments, about 1 h
bash scripts/17_run_votes.sh                 # repeated judging, about 15 h
python -I scripts/12_kgx_audit.py; python -I scripts/13_synonym_coverage.py; python -I scripts/15_wrong_mappings.py
```

followed by the analysis scripts of section 1 and `python -I scripts/20_share_bundle.py` for the report figures.

## 4. The predicate-mapping experiment (reports/predicates/)

`reports/predicates/predicate_mapping.md` asks whether other predicates for the PubTator edges would be better
supported by the abstracts (requested by Matt Brush). Each sampled pair was judged once under its current Biolink
predicate, under PubTator's own relation type with PubTator's own definition, and under several Biolink alternatives.

Reproduce the report tables and figure from the stored verdicts (after the restore in section 1):

```bash
python -I scripts/27_analyze_predicates.py   # results/tables/predicates_*.csv and results/figures/predicates.png
```

To rebuild the experiment from the KGX instead: `scripts/24_pubtator_relations.py` recovers each pair's PubTator
relation type from `relation2pubtator3.gz`, `scripts/25_predicate_experiment.py` builds the candidate predicates and
their definitions (PubTator's Table 2 and Biolink 4.4.3), `scripts/26_run_predicates.sh` runs the judging on a vLLM
server, and `scripts/27_analyze_predicates.py` analyses it.
