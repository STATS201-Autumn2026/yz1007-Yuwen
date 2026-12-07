# Predicted sentences as counterfactuals: testing a machine-learning benchmark for selective enforcement in Chinese criminal courts

## Acknowledgements and author contributions

<img align="right" width="172" src="assets/dku-signature-white.png" alt="Duke Kunshan University, 昆山杜克大学">

**Course submission.** Submitted to STATS 201 Introduction to Machine Learning for Social Science, instructed by Prof. Luyao (Sunshine) Zhang, Duke Kunshan University.

**Project acknowledgement.** This project began in STATS 201, Machine Learning for Social Science, at Duke Kunshan University. We thank Prof. Luyao Zhang, our course instructor and research mentor, for her kind insights on different research methods, as well as her introduction to related literature on machine learning in law. We thank Shilin Ou for his kind encouragement on undergraduate research opportunities.

**Team contribution statement.** Yuwen Zhou (solo author): conceptualization, data curation, methodology, software, formal analysis, visualization, and writing of the original draft and its revisions. 

<br clear="all">

## Poster

[![A0 poster. A text model of the case facts is a better sentencing benchmark than the charge-cell mean, but it hides a planted bias unless it is cross-fitted by locality.](poster.png)](poster.pdf)

[Open the A0 poster PDF](poster.pdf) · **Editable team design** https://canva.link/e8hrjwjujj625z8. 

## Table of contents

[Question and contribution](#question-and-contribution) · [Data and paper](#data-and-paper) · [Method map](#method-map) · [Frontier comparison](#frontier-comparison) · [Findings and reproduction](#findings-and-reproduction) · [Roadmap and SDG](#roadmap-and-sdg) · [Review and revisions](#review-and-revisions) · [Learning and handoff](#learning-and-handoff) · [Statements and references](#statements-and-references)

## Question and contribution

Industrial policy does not always work through subsidies and tariffs. A state can also favour firms and places by how hard it enforces the law against them. A lighter sentence for a favoured defendant shows up in no budget line, and it is hard to see without asking what the same case would have received elsewhere. Any claim of selective enforcement therefore rests on a counterfactual. This project asks whether a machine-learning prediction built from the case facts can supply one. It also asks what that prediction has to pass before the gap between the actual and the predicted sentence, the *enforcement wedge*, counts as evidence of selectivity.

The population is published Chinese criminal judgments with a fixed-term prison sentence, as collected in CAIL2018. The intended users are researchers and court monitors who compare outcomes across defendants, courts or places. The closest published work uses predictions as benchmarks for judges. Kleinberg et al. (2018) compare bail decisions with predicted risk. Arnold, Dobbie and Hull (2022) measure discrimination as the racial disparity in release among defendants with the same potential for pretrial misconduct. Liebman et al. (2020) set out what Chinese court decisions can and cannot support as data, and Wang (2015) shows that the Chinese party-state strengthened its courts selectively, chiefly where it depended on foreign investors. This project does not estimate selectivity. It offers a validation protocol for the benchmark itself: five tests that a counterfactual must pass first, run on the 237,738 held-out judgments of CAIL2018-Large and replicated on the 30,973 of CAIL2018-Small. The protocol exposes one failure that a fit statistic hides. A flexible model trained on biased courts learns the bias and stops reporting it. The failure grows with the training sample, and cross-fitting by locality repairs it.

**What is observed and what is proposed.** The whole analysis comes from running `notebooks/00_colab_run_all.ipynb` in Colab on CAIL2018-Large and CAIL2018-Small. The selectivity test itself, comparing wedges for state-linked and private defendants, is proposed and unrun, because CAIL2018 carries no firm identities. This is a pilot feasibility test for my further research.

**Project paper.** [Full URL to the report or public manuscript and version.] **Project repository.** <https://github.com/STATS201-Autumn2026/yz1007-Yuwen>, mirrored at <https://github.com/YuwenDKU/yz1007-Yuwen>. [Release tag of the submitted version.]

## Data and paper

| Major dataset | Hugging Face dataset and revision | Associated dataset paper | Scope and reuse |
|---|---|---|---|
| CAIL2018 (Chinese AI and Law Challenge), all six splits, 2,168,025 records | Full data: [china-ai-law-challenge/cail2018](https://huggingface.co/datasets/china-ai-law-challenge/cail2018), parquet revision `ff3af93149c04e4c768f337783afea0ed31cca3e`, downloaded by the notebooks. Notebook 01 checks every file against its SHA-256.<br><br>Course copy: [DKU-STATS201-Autumn2026/Yuwen-Zhou-cail2018-course-sample](https://huggingface.co/datasets/DKU-STATS201-Autumn2026/Yuwen-Zhou-cail2018-course-sample), a 900-case teaching sample drawn from CAIL2018-Small (revision `272ce9b`). It is not used in this analysis. | Xiao, C., Zhong, H., Guo, Z., Tu, C., Liu, Z., Sun, M., Feng, Y., Han, X., Hu, Z., Wang, H., & Xu, J. (2018). CAIL2018: A large-scale legal dataset for judgment prediction. arXiv. <https://arxiv.org/abs/1807.02478> | One published criminal judgment per record: fact description, charges, statutes and sentence. There are no court identifiers, decision dates or party identities. The dataset card states no licence. The creators ask users to cite the paper. The notebooks download the data at run time, and no case text is stored in this repository. |

**From a judgment to a measure.** The outcome is log(1 + months) of fixed-term imprisonment. Death and life sentences are set aside. The benchmark sees four inputs:
- the recorded charge set;
- the largest yuan amount and drug weight written in the facts;
- character n-grams of the fact text, with place names masked;
- outcome-language flags, which record whether the facts quote a sentencing recommendation or words such as 缓刑.

Locality is read from the procuratorate that opens the narrative, for example 公诉机关某某市某某区人民检察院. It is canonicalised to a county-level key and found for 53% of held-out cases in Large and 54% in Small. Later place mentions are not used, because they usually name the crime scene.

**How validity was checked.** Notebook 01 audits the data before any model sees it:
- **Duplicates.** Exact duplicates are dropped within each split. Any validation or test case identical to a training case is also dropped, so no test case has a twin in training.
- **Selection into locality.** Cases with an identified locality carry slightly longer sentences than the rest and fewer mitigation cues: 23% against 32% in the Large training split, and 21% against 27% in Small's.
- **Masking.** On a sample of 3,000 texts, the case's own locality survives masking in 0.2% of them, but a town, village or street name remains in 50%. That residue is why notebook 03 tests for absorption.

## Method map

[![Appendix A. Project method map from the social-science question through data, empirical purpose, method and evaluation, with the revisions that fed back into measurement.](assets/Appendix_A_Method_Map.png)](assets/Appendix_A_Method_Map.png)

[Open the GitHub map](assets/Appendix_A_Method_Map.png) · **Shared diagram** [Download the editable draw.io file](assets/Appendix_A_Method_Map.drawio) 

Appendix A traces the question through measurement, empirical purpose, method, and evaluation and revision. It is generated by `notebooks/05_method_map.ipynb`, so the PNG and the editable file stay identical. Its key assumption is stated on the map: given the recorded facts and charges, unrecorded differences between cases are unrelated to favoured status. Layout adapted from the STATS 201 Appendix A starter. Author: Yuwen Zhou.

## Frontier comparison

The conventional baseline is the "same offence, same sentence" comparison. It uses the mean sentence for the recorded charge set (B1) and, as a stronger version, a ridge model of charge × amount and drug weight (B2). The frontier method (M2) is a hashed character n-gram model of the fact text fitted to the B2 residual, with place names masked and cross-fitting by locality in the sense of Chernozhukov et al. (2018). The target, splits and compute budget stay fixed: log(1 + months), the official CAIL2018 splits, and the two CPU cores of a free Colab runtime. The primary comparison is CAIL2018-Large. Its models are trained on 1,613,742 judgments and tested on 237,738 held-out judgments from the first-stage and final tests, after duplicates and death and life sentences are removed. Of the test localities, 1,196 have at least 30 held-out cases. CAIL2018-Small is the replication, with 149,520 training cases, 30,973 test cases and 55 such localities. On Colab, the Small models took 13 minutes and the Large models 77.

| Metric and unit | Preferred direction | Baseline | Frontier method | Evidence and limit |
|---|---|---|---|---|
| Held-out R², log(1 + months) | Higher | B1 0.511 · B2 0.569 | M2 0.678 (95% CI 0.675–0.681) | Observed, Large. Small: B1 0.37, B2 0.43, M2 0.53. On the final test alone (35,484 cases), M2 scores 0.63 against 0.56 for B2. Only 5 final-test cases duplicated earlier splits exactly, against 12,155 removed from the first-stage test, so near-duplicates of training cases may inflate the pooled gain. |
| Within-charge R² | Higher | B1 0 by construction · B2 0.14 | M2 0.38 | Observed, Large. Small: B2 0.10, M2 0.26. Measures the variation a "same offence" comparison leaves unexplained. |
| Mean absolute error, months | Lower | B1 10.3 · B2 13.5 | M2 13.4 | Observed, Large, and misleading as reported. B2 extrapolates on extreme amounts and drug weights, and M2 inherits those predictions. 946 of 237,738 M2 predictions exceed the 300-month ceiling on a combined fixed term (Criminal Law, art. 69), and the largest is about 300,000 months. Capped at the ceiling, the MAE is B1 10.3, B2 9.7 and M2 8.7. R² rises by less than 0.01, and the placebo, planted-bias and absorption results move by no more than 0.002 ([notebook 06](notebooks/06_bounded_predictions_check.ipynb)). Median error: B1 3.3, B2 3.3, M2 2.7. |
| Case-mix placebo, mitigation: wedge gap in log points between localities above and below the median share of cases citing surrender, confession, restitution or forgiveness | Closer to 0 | B1 −0.017 (se 0.012) · B2 −0.033 (se 0.011) | M2 −0.005 (se 0.006) | Observed, Large, 1,196 localities. The raw gap is −0.003. B2 expects sentences about 0.03 log points longer in high-mitigation localities, given their charges and amounts, so a benchmark that sees the charges but not the mitigation reads average sentences as leniency. Small (55 localities): B1 −0.125, M2 −0.102. That gap does not reappear on Large. |
| Case-mix placebo, aggravation: the same split by the share of cases citing recidivism or prior records | Closer to 0 | B1 0.042 (se 0.012) · B2 0.030 (se 0.011) | M2 −0.006 (se 0.006) | Observed, Large. The raw gap is 0.130. M2 is the only benchmark whose gap lies within one standard error of zero on both cues. |
| Precision on a −0.10 bias planted in random localities, mean standard error over 500 draws | Lower | B1 0.012 · B2 0.011 | M2 0.006 | Observed, Large. With 1,196 localities every benchmark detects the bias in every draw, so precision replaces power as the margin. M2 halves the standard error, and coverage of the 95% interval stays at 96–97%. Small: power B1 0.59, B2 0.68, M2 0.85. |
| The same −0.10 bias, planted with probability 0.75 in high-mitigation localities and 0.25 elsewhere; mean estimate | Closer to −0.10 | B1 −0.108 · B2 −0.117 (95% CI coverage 69%) | M2 −0.102 (coverage 97%) | Observed, Large. Each benchmark's overstatement is half its mitigation placebo gap, as it should be when favour tracks case mix at these probabilities. On Small, where the placebo gaps were large, every benchmark overstated (B1 −0.164, M2 −0.152). On Large, M2 almost removes the distortion. |
| Share of a planted −0.20 bias hidden by the benchmark | Lower | B2 −3% | M2 masked 25% · place names kept 62% · cross-fitted −2% | Observed, Large; the bias is planted in training and test outcomes for a hashed half of localities. Absorption grows with the training sample, from 15% and 44% on Small. Masked text probably still carries each locality's drafting habits, and eleven times as many training cases give the model more of them to learn. Cross-fitting holds absorption near zero in both releases; negative values are slight overstatements, within one standard error. |
| Fine-tuned legal transformer, e.g. Lawformer, same metrics | Higher R², lower absorption | — | — | Proposed and unrun. Needs a GPU. The rise in absorption from Small to Large suggests that a larger model would absorb more still unless cross-fitted. |

**Decision rule.** Adopt M2 as the counterfactual only if three conditions hold. It must beat B1 and B2 on fidelity and on the placebo. Once cross-fitted, it must hide less than 5% of a planted bias, as B2 does. Its gains must survive on cases without outcome language. On CAIL2018-Large, M2 meets all three. Its R² is 0.68 against 0.57 for B2, and 0.67 against 0.57 on cases without outcome language. Its placebo gaps lie within one standard error of zero on both cues, where B2 leaves −0.033 and 0.030. Cross-fitted, it recovers the planted bias in full (−0.204 against −0.20). Small agrees on every condition. The masked, cross-fitted M2 is therefore the benchmark for the selectivity test, with two provisos. Predictions are capped at the legal range before any comparison in months, which the next run should do inside notebook 02. The gain is also reported on the final test alone (0.63 against 0.56) until near-duplicates of training cases have been screened out.

**Where to check.** Large: [`fidelity.csv`](results/tests/large/fidelity.csv), [`fidelity_by_test_split.csv`](results/tests/large/fidelity_by_test_split.csv), [`case_mix_placebo.csv`](results/tests/large/case_mix_placebo.csv), [`planted_bias_simulation.csv`](results/tests/large/planted_bias_simulation.csv), [`absorption.csv`](results/tests/large/absorption.csv), [`sample_flow.csv`](results/large/sample_flow.csv) and [`progress.log`](results/progress.log) for the timings. The same tables for Small are in [`results/tests/small/`](results/tests/small). The capped-prediction check is [`notebooks/06_bounded_predictions_check.ipynb`](notebooks/06_bounded_predictions_check.ipynb), with its output in [`bounded_check.csv`](results/tests/large/bounded_check.csv). It reads only the committed predictions and runs in about two minutes.

## Findings and reproduction

**Main finding.** Reading the case facts makes a better counterfactual. On CAIL2018-Large, held-out R² rises from 0.51 under the charge-cell mean and 0.57 under the charge × size ridge to 0.68 under the text model, and the share of within-charge variation explained rises from 0 to 0.38. The text model is also the only benchmark whose placebo gap lies within one standard error of zero on both cues, where B2 leaves −0.033 and 0.030. Flexibility has a cost the fit statistic does not show. When the training courts are themselves biased, the masked text model hides 25% of a planted bias, and the model that keeps place names hides 62%, up from 15% and 44% on Small, where the training sample was eleven times smaller. Cross-fitting by locality brings both to about zero (−2% and 0%). Fit is measured on all 237,738 held-out cases. The placebo and planted-bias tests use the 53% with an identified locality. Small replicates the ranking and the repair, but it leaves a placebo gap of −0.102 for M2 that cannot by itself separate benchmark error from real local leniency. Two limits remain. CAIL2018 has no court or firm identifiers, so the tests validate the benchmark and say nothing yet about selectivity. Near-duplicates of training cases may also inflate the pooled fit, since the gain is smaller on the final test alone (0.63 against 0.56).

[![Figure 1. (a) Held-out fit, overall and within charge. (b) Case-mix placebo. (c) Recovery of a bias planted in the training data.](assets/figures/fig_main.png)](assets/figures/fig_main.png)

**Figure 1.** Data: CAIL2018 revision `ff3af93`, CAIL2018-Large. Values: [`results/summary.json`](results/summary.json), with full tables in [`results/tests/large/`](results/tests/large) and the Small replication in [`results/tests/small/`](results/tests/small). Code: [`notebooks/03_wedge_tests.ipynb`](notebooks/03_wedge_tests.ipynb) runs the tests and [`notebooks/04_figures_and_poster.ipynb`](notebooks/04_figures_and_poster.ipynb) draws the figure. Supporting figures are in [`assets/figures/`](assets/figures).

| To reproduce one result | Project instructions |
|---|---|
| Start | Open [`notebooks/00_colab_run_all.ipynb`](notebooks/00_colab_run_all.ipynb) in Colab with the badge below and choose a CPU runtime; no GPU is needed. Dependencies are in [`requirements.txt`](requirements.txt), which sets lower bounds only. The committed results come from Colab with Python 3.13 (numpy 2.4, pandas 2.2, scikit-learn 1.6). The code was also tested on Python 3.12 (numpy 2.0, pandas 2.2, scikit-learn 1.6) and Python 3.14 (numpy 2.5, pandas 3.1, scikit-learn 1.9). The data take about 1.2 GB of disk. The Small run fits in 7 GB of RAM. The Large run completed on a Colab CPU runtime; its peak memory was not logged. |
| Run | In section 1, set `RELEASES = "small"` or `"small,large"`, then choose Runtime → Run all. On Colab, model fitting took 13 minutes for Small and 77 for Large ([`results/progress.log`](results/progress.log)), plus the download and the tests. The notebook clones this repository and runs notebooks 01–05 in one runtime, at Hugging Face revision `ff3af93`. Progress lines appear every 30 seconds. Each notebook can also be run alone, provided earlier outputs exist. |
| Check | In `results/summary.json`, `"large"` → `"r2"` → `"M2"` should be ≈ 0.68, and `"large"` → `"absorption"` → `"M2c_cf"` should have a first entry ≈ −0.20, which is the planted −0.20 recovered after cross-fitting. Under `"small"`, the same R² is ≈ 0.53. Notebook 06 asserts that it reproduces the committed tables before it applies the cap. Seeds are fixed, but small differences across library versions are expected in the third decimal. Notebook 01 stops if a file fails its SHA-256 check. Executed notebooks and a zip of all results are saved at the end. |

| Notebook | What it does | Open |
|---|---|---|
| 00 Run all | Clones the repository, runs 01–05 in order and zips the results | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YuwenDKU/yz1007-Yuwen/blob/main/notebooks/00_colab_run_all.ipynb) |
| 01 Data audit | Pinned download, checksums, duplicates, release differences, locality selection, masking audit | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YuwenDKU/yz1007-Yuwen/blob/main/notebooks/01_data_audit.ipynb) |
| 02 Counterfactual models | B0–B2 and the text models M1, M2 and M2u, plus contaminated and cross-fitted variants; writes held-out predictions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YuwenDKU/yz1007-Yuwen/blob/main/notebooks/02_counterfactual_models.ipynb) |
| 03 Wedge tests | Fidelity, neutrality, locality dispersion, case-mix placebo, planted bias, absorption, minimum detectable effect | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YuwenDKU/yz1007-Yuwen/blob/main/notebooks/03_wedge_tests.ipynb) |
| 04 Figure and poster | Figure 1 and the A0 poster from `results/summary.json` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YuwenDKU/yz1007-Yuwen/blob/main/notebooks/04_figures_and_poster.ipynb) |
| 05 Method map | Appendix A as draw.io and PNG | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YuwenDKU/yz1007-Yuwen/blob/main/notebooks/05_method_map.ipynb) |
| 06 Bounded-prediction check | Caps predictions at the 300-month legal ceiling and reruns the tests from notebook 03 on the committed predictions; no data download | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YuwenDKU/yz1007-Yuwen/blob/main/notebooks/06_bounded_predictions_check.ipynb) |
| Teaching unit | Simulated cases: case-mix confounding, absorption, cross-fitting | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YuwenDKU/yz1007-Yuwen/blob/main/teaching/wedge_teaching_unit.ipynb) |

The repository is public, so the badges open without a GitHub sign-in. If it is made private, the clone cell asks for a read-only token, which is used once and not saved.

## Roadmap and SDG

**Appendix B.** The limitation that shaped this roadmap is the data's silence on who the defendant is and which court decided. Without firm identities, court identifiers and dates, the project can validate a counterfactual but cannot test selectivity. Each step below says what would change that.

| Area | Next question | Data or design | Evaluation check |
|---|---|---|---|
| Data and measurement | Can locality be identified for more than 54% of cases without picking up crime scenes? | Court names from the judgment header in China Judgments Online, linked to a county gazetteer | Agreement with a hand-coded sample of 500 judgments, and selection on observables (notebook 01, section 5) |
| Explanation | Which facts drive the gain within each charge? | Grouped attributions over n-grams for mitigation, amount and harm | Stability of the top features across folds, with outcome language excluded |
| Prediction | Does a legal-domain transformer beat M2 without absorbing more? | Fine-tune a Chinese legal language model on the same split, with the same cross-fitting | Same table as above: R², within-charge R², placebo gap and absorption |
| Causal inference | Are state-linked defendants sentenced more lightly than the facts predict? | Link judgments to firm ownership. Compare cross-fitted wedges before and after court-centralisation reforms in a difference-in-differences design | Pre-trends in wedges, the case-mix placebo, and a planted-bias test at the reform boundary |
| Optimization | Where would an audit of sentencing disparity be most informative? | Allocate a fixed audit budget across localities by wedge dispersion and the minimum detectable effect | Power at the budget, using the MDE formula in notebook 03, section 8 |
| Frontier | Does the benchmark transfer across releases? | Train on CAIL2018-Large and test on Small, and the reverse | Change in R² and absorption across releases |

**Feasible frontier test.** Run the Large release with the same five tests. Owner: Yuwen Zhou. Decision rule: keep M2 as the preferred counterfactual if, on Large, cross-fitted absorption stays below 5% and the placebo gap is no larger than under B2. Otherwise revert to B2. Result: run on Colab, with the models fitted in 77 minutes. Cross-fitted absorption is −2%, and the M2 placebo gap is −0.005 against −0.033 for B2, so M2 is kept. Next step: screen near-duplicates of training cases, for example by MinHash on the fact text, and re-estimate the gain on the final test. Move the 300-month cap from notebook 06 into notebook 02.

**SDG.** The relevant target is 16.3, which promotes the rule of law and equal access to justice, and secondarily 16.6, on effective, accountable and transparent institutions. The stakeholders are criminal defendants and those who monitor courts. A measurable indicator would be the cross-fitted wedge gap between defendant groups, reported with its minimum detectable effect. The trade-off is between transparency and defendant privacy: better locality and identity linkage makes the test sharper and the defendants easier to identify. This project contributes a potential tool. It has not measured any change in judicial behaviour.

## Review and revisions

**Appendix C.** The question has passed through three designs. It began as a near-boundary study of whether Baidu hot-search exposure changes criminal sentencing. That design stalled at validation, because a ranking position is not a cardinal score and cases that never trended cannot be placed just below the cutoff. The midterm proposal in the course repository turned to prediction. It used a 900-case CAIL2018 pilot that predicted recorded charges from case facts and compared accuracy with calibration. This project keeps the facts-to-outcome pipeline but changes two things. The target becomes the sentence, and the purpose becomes inference: the prediction serves as the counterfactual for a selective-enforcement test on all 2.17 million records. Each revision below was prompted by a check that failed.

| Decision | Reason | Change and location | Verification |
|---|---|---|---|
| Read locality only from the procuratorate that opens the narrative | An unanchored match picked up crime scenes and anonymised names such as 某某县 | `PROC_RE` and `locality_units` in [`src/cfwedge.py`](src/cfwedge.py) | Notebook 01, section 5: localities found for about 54% of cases, with the selection reported |
| Keep units whole, so 广州市 is not split into 广州 and 市 | Unit suffixes were split, which broke locality keys | `UNIT_RE` lookaheads in `src/cfwedge.py` | Locality counts per release in notebook 01 |
| Never mask ordinary words that resemble place stems | 共和 inside 中华人民共和国 and words such as 资源 were being masked | `STEM_BLACKLIST` in `src/cfwedge.py` | Masking audit in notebook 01, `results/audit/masking_audit.csv` |
| Add cross-fitting by locality | Masked text still absorbed part of a planted bias | `M2c_f0` and `M2c_f1` in notebook 02 | Figure 1(c) and [`results/tests/large/absorption.csv`](results/tests/large/absorption.csv), with the Small counterpart in `results/tests/small/` |
| Report fit without outcome language | The top n-grams included 免予 and 单处, which partly reveal the sentence | Outcome-language flags in notebook 02, and fit without outcome language in notebook 03 | `r2_no_outcome_language` in `results/summary.json` |
| Add within-charge R² | Overall R² flatters any model that learns the charge; B1 explains no within-charge variation | Notebook 03, section 2 | [`results/tests/large/fidelity.csv`](results/tests/large/fidelity.csv), with the Small counterpart in `results/tests/small/` |
| Cap predictions at the 300-month legal ceiling before any comparison in months | On Large, B2 extrapolated on extreme amounts and drug weights, and M2 inherited the predictions, which inflated mean absolute error | Applied in [notebook 06](notebooks/06_bounded_predictions_check.ipynb); to move into notebook 02 | [`results/tests/large/bounded_check.csv`](results/tests/large/bounded_check.csv): M2 MAE falls from 13.4 to 8.7 months, and the other tests move by no more than 0.002 |

Retained after review: the log-months outcome, kept for comparability with sentencing studies, and the hashed linear text model, which fits the free-Colab budget and can be inspected through its n-gram weights.

**Peer review.** [Review given: whose project, the main point and where it was raised.] [Review received: the most important comment, the change it led to, and where that change can be verified.]

## Learning and handoff

**Appendix D.** [Individual reflection on intellectual and professional growth, written by the author under the course’s Human-Only rule. Explain how a pedagogy practice or learning-pathway milestone changed an independent research decision.]

Poster URLs:
1. A0 poster PDF: <https://github.com/STATS201-Autumn2026/yz1007-Yuwen/blob/main/poster.pdf>
2. Editable team design: <https://canva.link/e8hrjwjujj625z8>

**Handoff.** The reusable artifact is the teaching unit [`teaching/wedge_teaching_unit.ipynb`](teaching/wedge_teaching_unit.ipynb), documented in [`teaching/README.md`](teaching/README.md). Its intended learner is a social-science student or researcher about to use a predicted outcome as a benchmark for unequal treatment. In the activity, learners predict the sign of the placebo gap under each benchmark, and then whether a flexible model will recover a planted bias. Three assertions check the answers: the charge-only benchmark shows a gap below −0.04, the facts benchmark's gap is within ±0.02, and the cross-fitted model recovers −0.20 within ±0.05. Its next use is as a lab exercise before students run notebook 03 on real cases.

## Statements and references

**Course-project disclaimer.** The authors are responsible for the analysis and interpretations in this student project. The findings concern the properties of sentencing benchmarks. They are not findings about any court, judge, place or person, and they do not show that selective enforcement exists or is absent.

**Responsible AI.** Perplexity Computer, an AI system, assisted with code, analysis, figures and drafting. Its material outputs are the notebooks, `src/`, the figures, the poster layout and drafts of this README. [State who checked the AI-assisted code and numbers and how, for example by rerunning notebook 00 and comparing `results/summary.json`.]

**Open science.** Code, results and figures are versioned in this repository under the MIT License. The CAIL2018 data stay under their creators' terms. They are downloaded at a pinned revision with checksum checks and are not redistributed. Result files hold case identifiers, charges, county-level locality keys and numbers, but no case text. Any figure can be reproduced by running notebook 00, or notebooks 01–05 in order. Notebooks 01–03 show the outputs of a Small run, and notebooks 04 and 06 show the Large results. The Large tables come from the Colab run of both releases, in `results/large` and `results/tests/large`, with timings in `results/progress.log`. Cite the repository with [`CITATION.cff`](CITATION.cff).

**Individual honor pledge.** I have neither given nor received any unacknowledged aid on this project. [Name and date]

**References and visual permissions.**

- Arnold, D., Dobbie, W., & Hull, P. (2022). Measuring racial discrimination in bail decisions. *American Economic Review, 112*(9), 2992–3038. <https://doi.org/10.1257/aer.20201653>
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal, 21*(1), C1–C68. <https://doi.org/10.1111/ectj.12097>
- Criminal Law of the People's Republic of China (as amended to 2020), art. 69. English translation by the Supreme People's Procuratorate. <https://en.spp.gov.cn/2020-12/26/c_948417_3.htm>
- Kleinberg, J., Lakkaraju, H., Leskovec, J., Ludwig, J., & Mullainathan, S. (2018). Human decisions and machine predictions. *The Quarterly Journal of Economics, 133*(1), 237–293. <https://doi.org/10.1093/qje/qjx032>
- Liebman, B. L., Roberts, M. E., Stern, R. E., & Wang, A. Z. (2020). Mass digitization of Chinese court decisions: How to use text as data in the field of Chinese law. *Journal of Law and Courts, 8*(2), 177–201. <https://doi.org/10.1086/709916>
- Wang, Y. (2015). *Tying the autocrat's hands: The rise of the rule of law in China*. Cambridge University Press. <https://doi.org/10.1017/CBO9781107785342>
- Xiao, C., Zhong, H., Guo, Z., Tu, C., Liu, Z., Sun, M., Feng, Y., Han, X., Hu, Z., Wang, H., & Xu, J. (2018). *CAIL2018: A large-scale legal dataset for judgment prediction* (arXiv:1807.02478). arXiv. <https://arxiv.org/abs/1807.02478>
- Visuals: all figures and Appendix A were produced by the notebooks in this repository. Notebook 04 lays out the poster, and the committed `poster.pdf` and `poster.png` are exports of the same layout finished in Canva. The poster follows the STATS 201 A0 master in [sunshineluyao/ml4ss](https://github.com/sunshineluyao/ml4ss). Nunito by Vernon Adams and contributors, SIL Open Font License 1.1, fetched from Fontsource at run time.

**University mark.** Duke Kunshan University supplies the bilingual mark. It identifies the course affiliation. DKU retains the rights to its logo. [DKU Communications and Brand Identity Guide](https://www.dukekunshan.edu.cn/media/) · [Original logo artwork](https://www.dukekunshan.edu.cn/images/uploads/2021/08/large_dku-Logo-e1649298929570.png)
