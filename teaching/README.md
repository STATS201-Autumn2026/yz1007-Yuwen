# Teaching unit: when does a predicted sentence make a fair counterfactual?

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YuwenDKU/yz1007-Yuwen/blob/main/teaching/wedge_teaching_unit.ipynb)

I made this just to better articulate how my counterfactual is built and what its role is in my research. It is not required, and not a necessary component to understand my research design.

**Intended learner.** Social-science students and researchers who know linear regression and are about to use a machine-learning prediction as a benchmark for unequal treatment. The STATS 201 level is about right. No legal background is needed.

**Time and setup.** 30–40 minutes. The notebook uses simulated cases only, so it needs no download and runs in seconds on Colab or a laptop (numpy, pandas, scikit-learn).

**What it teaches.** The project's main lessons, shown in a world where the truth is known:

1. A benchmark that ignores legally relevant facts makes some places look favoured when none are (case-mix confounding).
2. A flexible benchmark trained on the same courts can learn the bias it is meant to detect, and so hide it (absorption).
3. Cross-fitting by the unit of suspected favouritism stops the model from learning that unit's treatment.

**Activity.** Before running section 3, learners write down the sign of the gap they expect under each benchmark and explain why. Before section 4, they predict whether a flexible model will recover a planted −0.20 bias.

**Answer check.** Two `assert` cells confirm the expected pattern. The charge-only benchmark shows a spurious gap below −0.04, the facts benchmark shows a gap within ±0.02, and the cross-fitted model recovers the planted bias to within ±0.05. With the fixed seed, the printed values are −0.076, +0.011, −0.002 for the flexible model and −0.201 after cross-fitting.

**Link to the project.** Notebooks 02 and 03 run the same tests on 2.17 million CAIL2018 judgments (sections 5–7 of notebook 03). The discussion question at the end asks why masking place names in real case texts reduced absorption but did not remove it.

**Reuse.** MIT License, like the rest of the code. Adapt freely and cite the repository (see `CITATION.cff`).
