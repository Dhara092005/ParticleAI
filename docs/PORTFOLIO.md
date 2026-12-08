# Portfolio and interview preparation

## Suggested GitHub description

Reproducible ATLAS Higgs-event classification with five ML models, training-only pipelines, weighted AMS evaluation, SHAP explanations and an eleven-view Streamlit dashboard.

Repository: [Dhara092005/ParticleAI](https://github.com/Dhara092005/ParticleAI). Use the [timed demo walkthrough](DEMO.md) when recording a portfolio video. This document supplies copy for a CV or portfolio; it does not claim that an external CV, profile or video has been published.

Suggested topics: `machine-learning`, `particle-physics`, `higgs-boson`, `cern-open-data`, `atlas`, `scikit-learn`, `xgboost`, `shap`, `streamlit`, `scientific-computing`, `python`, `reproducible-research`.

## CV bullets

- Built ParticleAI, a modular Python platform for classifying simulated Higgs signal/background events from the official ATLAS open-data release.
- Implemented five classifiers, training-only preprocessing and cross-validation, validation-based selection, and isolated held-out evaluation with weighted Approximate Median Significance.
- Developed an eleven-view Streamlit dashboard for scientific data exploration, model comparison, SHAP explanations, validated single/batch inference and model lifecycle controls.
- Added automated unit/integration tests, pinned environments, container configuration and GitHub Actions checks for reproducible development.

Only include measured performance from your saved experiment report, specifying sample size and split. Do not imply CERN employment, collaboration membership or endorsement. Review PROJECT_STATUS for the tests and deployment checks actually executed.

## Short project entry

**ParticleAI — reproducible scientific machine learning** · Python, scikit-learn, XGBoost, SHAP, Streamlit, Docker

Built an educational platform that classifies simulated ATLAS events using 30 physics features. Implemented five model families, training-only preprocessing/tuning, validation threshold comparisons, explainable inference and audited candidate/evaluation workflows. The recorded 12,000-event experiment achieved held-out ROC-AUC 0.894644, with low signal recall 0.056911 at its validation-selected AMS threshold; newer candidates remain internally validated and await independent evaluation. Automated checks include 144 tests on the Linux host and inside Docker.

## Beginner explanation

Imagine each simulated collision as a row in a spreadsheet. The columns describe measured energies, directions and masses. We show a learning algorithm examples whose class is known. It learns useful patterns, then we check it on examples it did not learn from. Background events can look similar to signal, so mistakes are expected. The dashboard helps inspect those mistakes and the features that influence a prediction.

## Interview questions and answers

**Why split before preprocessing?** A median or scale computed using test rows would leak information about the test distribution. A pipeline learns these values only from training rows, including inside CV folds.

**Why not include event weights as features?** Simulation weights are related to how events were generated and differ between classes. They can reveal the target in a way that would not be available for real unlabeled events. They belong in yield evaluation.

**What does AMS measure?** It approximates signal sensitivity from the weighted signal and background yields after a score cut. A constant background regularizer stabilizes it. It is not a full discovery significance calculation.

**Why scale held-out weights?** A small stratified subset represents only part of the release. Inverse class inclusion correction estimates the yield at the original luminosity; otherwise the AMS scale changes with the number of sampled rows.

**Why compare to a dummy model?** It checks whether sophisticated methods improve over knowing only the class prior. A complex model should justify its cost with measurable discrimination.

**Why select using ROC-AUC and tune the threshold separately?** AUC compares ranking ability across thresholds. The AMS threshold implements a chosen scientific trade-off after selecting the model. Both decisions use validation data, leaving the test set for assessment.

**Why not claim that SHAP finds physical causes?** SHAP describes how a particular model distributes credit relative to chosen reference examples. Correlated inputs and simulation assumptions can change these attributions without changing physics.

**What would you improve?** Obtain genuinely independent evaluation data, substantiate detector/systematic variations with domain evidence, compare physically justified weighted-learning methods and review production hosting. Conditional uncertainty, training-only selection-stability studies, calibration candidates, drift diagnostics, local authentication and background jobs already exist; they do not establish detector validity or production readiness.

**What is your connection to CERN?** This is an independent student project using publicly available ATLAS data; it is not an official CERN project.

## Scientific methodology in plain language

Check data provenance first. Keep each event in exactly one partition. Learn processing and models from training events. Use validation events to choose the model and score cut. Freeze both choices, then evaluate on test events. Keep simulation weights separate to estimate expected yields. Report limitations and preserve the configuration so another person can repeat the study.
