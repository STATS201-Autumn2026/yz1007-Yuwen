# Chinese Criminal Sentencing: From Judicial Texts to Structured Data

A STATS 201 research project exploring how Chinese criminal judgments can be converted into structured data for sentencing research.

**Author:** Yuwen Zhou  
**Institution:** Duke Kunshan University  
**Course:** STATS 201
**Instructor:** Professor Luyao Zhang
**Project status:** Research design and data-feasibility assessment

## Overview

This project begins with a broader question:

> Does online public opinion influence criminal sentencing in China?

Answering this question requires reliable case-level information about sentencing outcomes, legally relevant case characteristics, and public attention. The immediate goal of this course project is narrower: develop and evaluate a reproducible workflow for extracting structured information from Chinese criminal judgments using an existing, accessible dataset.

The project prioritizes measurement quality and predictive evaluation rather than estimating a causal effect. A successful outcome would provide a foundation for future research connecting public attention to sentencing.

## Research Questions

### Current focus

How accurately can a text-processing workflow extract sentencing outcomes and selected case characteristics from Chinese criminal judgments?

If data availability and project time permit, a secondary question is:

> How well can selected case characteristics predict sentencing outcomes within a clearly defined sample?

### Long-term motivation

Do cases receiving greater online attention have different sentencing outcomes from otherwise comparable cases?

The current project does not claim to answer this causal question.

## Scope and Objectives

Within the seven-week course timeline, the project aims to:

1. Identify an accessible existing dataset of Chinese criminal judgments.
2. Select a manageable and clearly defined sample.
3. Develop a coding scheme for sentencing outcomes and selected case characteristics.
4. Build a reproducible text-to-data workflow.
5. Compare extracted values with manually checked reference labels.
6. Document errors, limitations, and opportunities for further research.
7. Evaluate a simple predictive baseline if the resulting dataset supports it.

The minimum deliverable is an evaluated information-extraction workflow, not a complete study of public opinion and judicial behavior.

## Research Design
![Appendix A project method map](docs/Appendix_A_Method_Map.png)

### 1. Data feasibility

The first stage will assess whether an existing dataset can support the project.

Checks will include:

- Whether judgment texts are accessible and usable.
- Whether the dataset contains relevant criminal cases.
- Whether sentencing information is available in the texts.
- Whether documentation explains the dataset’s coverage and construction.
- Whether the terms of access permit the intended analysis and sharing.

Liebman et al. (2020) provides an initial methodological reference for working with Chinese court decisions as text data. The availability and suitability of any associated datasets will be verified before implementation.

### 2. Sample definition

The sample will be restricted according to data availability and the course timeline. Potential restrictions include offense category, judgment year, court level, or document type.

The final inclusion and exclusion rules will be documented before evaluation.

### 3. Information extraction

The workflow will convert judgment texts into case-level records.

Candidate fields include:

[Place Holder]

The coding scheme will distinguish missing information, extraction failures, and fields that do not apply to a particular case.

### 4. Validation

A manually reviewed subset will serve as the reference for evaluating extraction performance.

Evaluation will address:

- Whether each selected field is extracted correctly.
- Which document structures or expressions produce errors.
- Whether performance varies across relevant subsets of the sample.
- Whether changes to the extraction procedure improve or reduce reliability.

Evaluation metrics will be selected to match the task. Categorical fields may be assessed using accuracy, precision, recall, or F1 scores. Numeric fields may be assessed using exact agreement and error magnitudes.

### 5. Optional predictive analysis

If a sufficiently usable dataset is produced, the project will test a simple model for predicting a clearly defined sentencing outcome.

This extension will:

- Specify the prediction target and available predictors.
- Establish a baseline for comparison.
- Separate model development from final evaluation.
- Report out-of-sample performance.
- Examine errors and sensitivity to reasonable analytical choices.

Predictive performance will not be interpreted as evidence that a variable causes a sentencing outcome.

## How the Proposal Evolved

| Component | Initial proposal | Revised course-project scope |
| --- | --- | --- |
| Main objective | Estimate the effect of online public opinion on sentencing | Develop reliable measurements and assess predictive feasibility |
| Identification strategy | Explore a regression discontinuity design based on Baidu hot-search rankings | Defer causal identification until the required data and assumptions can be assessed |
| Data construction | Build a new dataset linking public attention and court decisions | Begin with an existing accessible judgment dataset |
| Main deliverable | A causal analysis of public opinion and sentencing | A reproducible extraction workflow with validation results |
| Longer-term contribution | Explain public-opinion effects | Prepare a better measurement foundation for future research |

## Preliminary Literature-Search Exercise

An initial Google Colab exercise examined annual database matches for two broad queries:

- `machine learning in law`
- `quantitative analysis of law`

### Run record

- **Reported sources:** OpenAlex and Crossref
- **Unit:** Indexed works matching the recorded searches
- **Setting changed:** Starting publication year changed from 2025 to 2017
- **Exercise type:** Database-search exploration, not a simulation
- **Baseline or data split:** Not applicable to this search-count exercise

The resulting figure showed increasing annual matches for both queries, particularly after 2021.

These counts describe the output of the recorded searches. They do not establish research quality, the availability of usable judgment data, or the originality of this project. The exact queries, retrieval dates, source-specific results, and any deduplication procedure should be documented before treating the exercise as reproducible evidence.

## Planned Deliverables

- A documented research question and sample definition.
- A data dictionary and coding guide.
- A reproducible judgment-text extraction workflow.
- A manually checked validation sample, subject to data-sharing restrictions.
- Field-level evaluation results and an error analysis.
- An optional predictive baseline, if feasible.
- A final report explaining findings, limitations, and next steps.

## Proposed Repository Structure

The following structure is a plan; it does not indicate that these files already exist (placeholder for now).

    .
    ├── README.md
    ├── notebooks/
    │   ├── 01_xxxx.ipynb
    │   ├── 02_xxxx.ipynb
    │   └── 03_xxxx.ipynb
    ├── src/
    │   └── README.md
    ├── data/
    │   └── README.md
    ├── docs/
    │   ├── xxxxx.md
    │   └── xxxxx.md
    ├── figures/
    ├── results/
    └── references/

Raw judgment texts will not be committed unless their redistribution is permitted. If the source data cannot be shared, the repository will document access requirements and the steps needed to reproduce the analysis.

## Reproducibility

The implementation will document:

- Data sources, access dates, and usage restrictions.
- Sampling rules and exclusion criteria.
- Variable definitions and coding decisions.
- Text-processing and extraction procedures.
- Software dependencies and execution order.
- Validation procedures and evaluation metrics.
- Random seeds and data splits, where applicable.

Installation and execution instructions will be added once the workflow and dependencies are finalized.

## Limitations and Responsible Use

### Data coverage

The project will describe the coverage of the selected dataset rather than assume that it represents all Chinese criminal cases.

### Measurement

An extracted value is not automatically a valid research measure. Coding rules and manual validation will be used to assess whether the structured data reflect the intended concepts.

### Public attention and public opinion

Public visibility and the content of public opinion are distinct concepts. Any future extension will need to define and measure them separately.

### Causal interpretation

Associations and predictive accuracy will not be presented as causal effects. The proposed hot-search-based design remains a future possibility, not an established identification strategy.

### Privacy and sharing

The project will minimize unnecessary personal information in shared outputs and review source-specific access and redistribution conditions before publishing data.

## Initial Reading

The following works motivate the project. Their inclusion does not imply that their datasets or methods have already been reproduced.

- Ash, E., & Poyker, M. (2024). Conservative news media and criminal justice: Evidence from exposure to Fox News Channel. *The Economic Journal, 134*(660). https://doi.org/10.1093/ej/uead108

- Liebman, B. L., Roberts, M. E., Stern, R. E., & Wang, A. Z. (2020). Mass digitization of Chinese court decisions: How to use text as data in the field of Chinese law. *Journal of Law and Courts, 8*(2), 177–201. https://doi.org/10.1086/709916

## Project Checklist

- [x] Define the initial research question.
- [x] Complete an initial literature-search exercise.
- [x] Revise the proposal in response to instructor feedback.
- [ ] Verify dataset access and usage conditions.
- [ ] Define the sample and coding scheme.
- [ ] Create a manually reviewed reference subset.
- [ ] Implement the extraction workflow.
- [ ] Evaluate extraction performance.
- [ ] Assess the feasibility of a predictive extension.
- [ ] Complete the final report and reproducibility documentation.

## Acknowledgments

This project develops from a STATS 201 Week 1 research reflection and instructor feedback on methodological scope, data feasibility, and achievable deliverables.
