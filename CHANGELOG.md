# Release notes

## Unreleased

- Added CSV validation summaries, record/column corrections, highlighted invalid cells and issue export before scoring; missing measurements remain valid for the saved imputer.
- Added prediction provenance/score interpretation, process-local operational metrics with content-free logs, recorded validation-comparison groups and a separate post-CI public deployment browser check.

- Switched free hosting to the original eleven-view app.py dashboard through a viewer-only launcher, preserving the preview layout. Added digest-verified full scientific runtime restoration and bounded streaming EDA while keeping owner mutations local.

- Added a separate public portfolio entry point for free Streamlit hosting, with six prediction/analysis views, an owner-exported digest-pinned runtime package, original-training-only analysis data and bounded public uploads. Local research/admin workflows remain separate.

- Added guided first-run readiness checks, explicit initial-training instructions, local dataset validation and a pre-launch setup diagnostic command. Fresh Model Training installations now show setup guidance; batch classification is disabled until the selected model/report passes verification.

- Organized verified local screenshots into a README gallery covering the dashboard, scientific analysis, model performance and single-event prediction, with historical-layout and score-interpretation captions.
- Expanded scientific limitations, including simulation-only scope, absent independent validation, low original operating-point recall and uncertainty assumptions.
- Added CONTRIBUTING.md with clean Python 3.12 setup, required checks, scientific safeguards, private-file rules and pull-request guidance.

## v1.0.0 — 2026-12-08

First public source release of ParticleAI, an independent educational Higgs signal/background classification project using official ATLAS open data.

### Included

- Eleven Streamlit views covering data exploration, scientific analysis, training, performance, SHAP explanations, single/batch prediction, research tools, project control and project information.
- Five model families, training-only preprocessing/CV, validation selection and AMS/recall threshold diagnostics.
- Candidate registry, background jobs, local account/API-token controls and frozen external-evaluation workflows with overlap screening.
- Validated CSV inference/export, research reports, reproducible configuration, pinned dependencies and Docker setup.
- README workflow diagram, installation instructions, scientific results/limitations and portfolio copy.
- CI runs lint, formatting, 144 tests on the Linux host, Docker build and 144 tests inside the container. Checkout/setup actions use Node.js 24 runtimes.

### Install and run

See [README.md](README.md#install-locally). Python 3.12 is required. Install `requirements-lock.txt`, initialize runtime folders, download the official CERN data and train an initial model before using prediction/results views.

### Source package boundaries

The release contains code, documentation and static presentation assets. Datasets, trained model binaries, environments, credentials, private state, external uploads and runtime reports are excluded. Empty `.gitkeep` files preserve required folders. GitHub's automatic source archives are sufficient to obtain the tagged source; this is not a pretrained model bundle or hosted service.

### Known limitations

- The recorded original 12,000-event run achieved test ROC-AUC 0.894644 but recall 0.056911 at its strict validation-selected threshold. Small-sample weighted AMS is unstable.
- Four tuned candidates have internal validation comparisons only. No genuinely independent external dataset has been supplied or scored.
- Scores are not verified real-detector probabilities. SHAP is associative; conditional bootstrap/stress diagnostics do not establish physical systematic uncertainty or scientific certification.
- Fourteen upstream Matplotlib/Pyparsing deprecation warnings remain in test output. They are separate from GitHub Actions runtime warnings.
- Public production hosting is not included. Local authentication and the proxy template do not establish production security readiness.

Software: [MIT](LICENSE). ATLAS data: CC0 1.0 with DOI attribution in the README. Neither CERN nor ATLAS endorses this independent project.
