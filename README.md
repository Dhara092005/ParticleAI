# ParticleAI

**Machine Learning-Based Higgs Boson Classification Using CERN Open Data**

[Live app](https://particleai-dhara.streamlit.app/) · [GitHub repository](https://github.com/Dhara092005/ParticleAI) · [CI checks](https://github.com/Dhara092005/ParticleAI/actions) · [Release notes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

A scientific computing portfolio project that classifies simulated ATLAS particle collisions as Higgs signal or background. Explore official data, compare five models, inspect weighted scientific sensitivity, explain model decisions and classify new event tables in an eleven-view Streamlit application.

Independent student project. Not affiliated with or endorsed by CERN or ATLAS; no CERN employment or membership is implied.

## Scientific background and objectives

Higgs bosons decay quickly. Their simulated decay products leave reconstructed measurements of energies, momenta, masses and directions. Background processes can look similar. ParticleAI learns statistical patterns in 30 such measurements while preserving a separate test split and physical simulation weights. The goal is reproducible classification and scientific interpretation, not a discovery claim.

The official release contains 818,238 events and labels across the full dataset. No artificial events replace scientific data. Tests use explicitly synthetic fixtures only.

## Features and stack

- Verified official gzip download, Adler-32 integrity, schema/duplicate checks and stratified sampling.
- Train-only median imputation, missing indicators, logistic scaling and metadata exclusion.
- Prior baseline, logistic regression, random forest, gradient boosting and XGBoost.
- Configurable hyperparameters, optional training-only 3-fold CV, validation model/threshold selection, timing and run tracking.
- Validation-only threshold explorer with AMS/precision/recall/F1 curves, physical signal/background yields, operating-point comparisons and frozen-test safeguards.
- Accuracy, precision, recall, F1, specificity, ROC-AUC, PR-AUC, confusion matrices and weighted AMS.
- Approximate permutation SHAP, individual contribution waterfalls and held-out permutation importance.
- Interactive EDA, single-event editing and bounded/validated CSV batch prediction.
- CSV record/column corrections, highlighted invalid cells, validation-issue export and explicit missing-value handling before scoring.
- Model run/name/threshold context in predictions, recorded validation-split comparison groups and process-local operational diagnostics.
- Pytest, Ruff, GitHub Actions, Docker and portable local operation.

Python 3.12 · Pandas · NumPy · SciPy · scikit-learn · XGBoost · SHAP · Streamlit · Plotly · Matplotlib · Seaborn · Joblib. Direct dependencies are pinned; the tested transitive closure is captured in `requirements-lock.txt` after verification.

Windows and Linux x86_64 use the official `xgboost-cpu` distribution: the same CPU API with a smaller installation and no unnecessary GPU runtime. Other platforms use `xgboost`. This project trains on CPU. See the [official XGBoost installation guide](https://xgboost.readthedocs.io/en/release_3.0.0/install.html#minimal-installation-cpu-only).

## Project workflow

ParticleAI separates model development, prediction and independent evaluation. New development runs exclude the original validation/test events and any reserved evaluation events; they save candidates without scoring a final test partition or replacing the active model.

![ParticleAI workflow: CERN data, model training, validation comparison, review and activation, validated event inputs, saved pipeline, classification, explanations and export](assets/workflow.png)

[View the full-size workflow diagram](assets/workflow.png)

The original setup evaluated its selected model on the initial held-out test split; that assessment is frozen. Later development runs follow the protected workflow above. Review and activation are explicit actions, and external assessment never activates a candidate automatically. Predictions use only the 30 physics features; metadata and physical weights are excluded from model inputs.

**Recorded local verification:** the original model remains active, and four tuned candidates are registered without activation. Models, datasets and private state are excluded from this source release; a fresh installation starts without these artifacts and must download data and train a model. Independent assessment requires a genuinely new labelled dataset with compatible features, units and documented provenance; no such dataset has been supplied or scored.

## Interface gallery

These screenshots were captured during earlier local verification using official simulated ATLAS events and the original saved model. Navigation and styling may differ from the current eleven-view application. They show local functionality; a fresh checkout requires data download and initial training, and no public application is hosted.

**Dashboard overview** — entry points for data exploration, training and prediction.

![ParticleAI dashboard with dataset summary and research workspace navigation](assets/screenshots/home.jpg)

**Scientific analysis** — signal/background distributions of reconstructed measurements, with missing measurements identified separately.

![Scientific analysis comparing simulated signal and background Higgs candidate mass distributions](assets/screenshots/analysis.jpg)

**Model performance** — the original frozen test results and separate validation model comparison. The displayed high precision accompanies low recall; see [Results](#results).

![Original model performance showing test ROC-AUC 0.8946 and recall 0.0569](assets/screenshots/performance.jpg)

**Single-event prediction** — an official example classified as background with raw signal score 0.0192 at the saved threshold. This older layout illustrates the input/result flow; the score is uncalibrated.

![Earlier single-event prediction layout showing physics inputs, background classification and saved threshold](assets/screenshots/single-prediction.jpg)

## Architecture

```text
ParticleAI/
├── .github/workflows/ci.yml
├── .streamlit/config.toml
├── assets/                 # official metadata and feature dictionary
├── config/settings.yaml
├── data/{raw,processed}/   # ignored scientific runtime data
├── models/                 # ignored trusted Joblib artifacts
├── notebooks/              # exploration and experiment entry points
├── reports/{figures,metrics}/
├── scripts/                # download and runtime-directory setup
├── src/                    # data, preprocessing, training, evaluation, XAI, prediction
├── tests/                  # synthetic-only automated software tests
├── docs/                   # dataset, methodology, architecture, user guide, portfolio
├── app.py                  # eleven named views via sidebar router
├── requirements.txt
├── requirements-lock.txt
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── AGENTS.md
├── PROJECT_STATUS.md
└── LICENSE
```

## Install locally

Install Python 3.12 first. Run commands from this `ParticleAI` directory.

Windows PowerShell (activation is optional; explicit interpreter paths avoid policy issues):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-lock.txt
.\.venv\Scripts\python -m scripts.setup
.\.venv\Scripts\python -m scripts.download_data
.\.venv\Scripts\python -m src.train --sample 12000
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m streamlit run app.py
```

macOS / Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m scripts.setup
python -m scripts.download_data
python -m src.train --sample 12000
python -m pytest -q
python -m streamlit run app.py
```

If installing direct dependencies for development, use `requirements.txt`; the lock file is the verified installation snapshot. Download requires CERN network access and roughly 300 MB temporary data space. Scientific dependencies and the environment need additional disk space. Open [localhost:8501](http://localhost:8501). The Dataset Explorer can also perform downloading; Model Training can run experiments.

To use the environment already created for this delivery on this machine, run `.\.venv\Scripts\python -m streamlit run app.py` from this project directory. Its base Python is stored in this workspace's `work/python` directory; recreate the environment using the commands above when moving or publishing the project.

## Guided first-run setup

Open **Overview → Get started** to check Python 3.12 and applicable locked package versions, locate the dataset and verify the selected local model. The checklist updates on **Refresh readiness**. Package checks inspect installed version metadata; native-library import failures can still require the troubleshooting steps in the [user guide](docs/USER_GUIDE.md#troubleshooting).

1. Install the pinned environment using the commands above. If Streamlit cannot start, run `python -m scripts.check_setup --environment-only` from the project directory; it reports missing dependencies without starting the dashboard.
2. Choose **Open data setup**, then **Download / verify official dataset**. Download progress, checksum verification and schema validation appear in Data explorer. Existing valid data is preserved on a failed download. **Validate local dataset** checks all local rows without downloading; a file's presence or valid schema alone does not establish CERN provenance.
3. For a fresh installation with no saved experiment, follow **Initial training instructions**: run `python -m scripts.setup`, then `python -m src.train --sample 12000` in the same pinned environment. Watch terminal progress; return to Overview and refresh after completion. Training is explicit and is never started by readiness checks. The first run assesses its selected model on the held-out test split once. Existing reports trigger protected development runs instead; do not delete results to repeat initial assessment.
4. Open single-event or batch prediction once the matching trusted local model/report passes checks. Single-event examples also need local data. Batch CSV preparation remains available before training, but classification is disabled until the selected model is ready.

`python -m scripts.check_setup` checks the same environment/file/model readiness outside Streamlit and exits with status 1 when action is needed. It never installs dependencies, downloads data, fits models, scores events, changes activation or consumes an evaluation protocol. No uploaded model files are accepted. See the [user guide](docs/USER_GUIDE.md#guided-setup) for recovery instructions.

## Experiments

```bash
python -m src.train --sample 12000
python -m src.train --sample 20000 --models logistic xgboost --tune
python -m src.train --full
python -m scripts.prepare_threshold_analysis  # diagnostics for an existing saved run
```

Sampling uses class stratification and seed 42 by default. Parameters live in `config/settings.yaml`; the UI accepts overrides. The first CLI setup run saves `models/best.joblib` and `reports/metrics/latest.json`. Once an anchor report exists, later CLI/UI experiments protect its validation/test IDs and save development candidates without final-test scoring or automatic activation. The registry's active pointer takes precedence over legacy files. Reports preserve exact split identifiers, configuration, threshold, curves and durations. Reusing the test split adaptively across experiments can overfit the analysis; freeze the final protocol before reporting.

## Results

The verified development experiment used 12,000 official events with 8,400/1,800/1,800 train/validation/test rows (seed 42). XGBoost was selected by validation ROC-AUC.

| Selected-model test metric | Measured value |
|---|---:|
| ROC-AUC | 0.894644 |
| Precision | 0.972222 |
| Recall | 0.056911 |
| F1 | 0.107527 |
| Weighted AMS | 0.619961 |

The validation AMS-selected threshold was **0.950776**. Its very low recall shows that this development operating point misses most signal events; the small weighted validation sample did not provide a robust score cut. These results should motivate a predeclared larger-sample/uncertainty study, without retuning against this test set.

Full measured comparison and verification are recorded in [PROJECT_STATUS.md](PROJECT_STATUS.md) and [docs/RESULTS.md](docs/RESULTS.md). Runtime JSON reports contain full curves, class reports and split IDs and are intentionally excluded from Git. Classification metrics are unweighted; AMS uses separate physical weights extrapolated to full-release yields. Small-sample AMS is unstable and is not directly comparable to a challenge leaderboard.

See the [interface gallery](#interface-gallery) for screenshots of local verification.

## Testing and quality

After successful main-branch CI, **ParticleAI live regression** checks the expected deployed Git revision, original eleven-view layout, scientific chart, official-example prediction/SHAP, invalid-upload feedback and public training boundary. Browser-test dependencies are isolated under deploy/checks/ and do not change app dependencies. Superseded commits are skipped without claiming live verification. See [deployment checks](deploy/README.md#automated-live-checks).

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Tests cover data validation, missing values, labels, leakage prevention, reproducible disjoint splits, AMS and normalization, all five classifiers, persistence, invalid input, single/batch inference, training locks and Streamlit smoke behavior. No CERN download is needed for routine tests. GitHub Actions runs lint, formatting, tests and a Linux Docker build. See PROJECT_STATUS for checks actually run in this environment.

## Live portfolio deployment

The live app at [particleai-dhara.streamlit.app](https://particleai-dhara.streamlit.app/) runs the same **app.py** dashboard and all eleven views as the local preview. The **deploy/community/streamlit_app.py** launcher restores a digest-pinned scientific runtime and applies public viewer access. The original theme, charts and prediction forms are shared; owner-only training, model/account changes and evaluation consumption remain local. Existing model, frozen report, validation snapshot and official data are downloaded from the separate **dashboard-runtime-v1** release, with no scientific binaries or private state committed to source Git. Hosted EDA uses bounded streaming samples of genuine full-release events; saved experiment partitions and metrics remain unchanged. See [hosting details](deploy/README.md#free-public-portfolio-hosting). Free hosting can sleep when idle.

## Docker

```bash
docker compose build
docker compose run --rm particleai python -m scripts.download_data
docker compose run --rm particleai python -m src.train --sample 12000
docker compose up
```

The app runs as a non-root user and binds to localhost:8501. Scientific runtime data is persisted through volume mounts. Ensure the mounted directories are writable by the container user on Linux. Docker is optional. Do not expose this research tool publicly without authentication and resource isolation.

Recorded verification: 144 Windows tests, Ruff lint/format checks, all eleven dashboard views, real-data background development/selection-stability jobs, research calculations and authenticated local HTTP predictions passed. External-assessment tests cover protocol freezing, CSV validation, overlap rejection, digest/single-use safeguards, background jobs, validation-derived threshold selection and report escaping. A genuine original-event negative control was rejected after screening all 818,238 reference events, without creating an external performance result. Browser CSV upload, classification and download passed with eight official training events; exported predictions matched the model within float32 CSV precision. [GitHub CI for commit 5970455](https://github.com/Dhara092005/ParticleAI/actions/runs/48078561897) passed 144 Linux-host tests, the Docker build and 144 container tests with no Actions runtime warnings. Fourteen upstream Python dependency deprecation warnings remain. See the [Actions page](https://github.com/Dhara092005/ParticleAI/actions) for subsequent runs.

## Source package and private files

Publish source code, documentation and static presentation assets only. Git exclusions keep scientific datasets, model binaries, runtime reports, environments, local databases, secrets and private account/evaluation state out of the source tree submitted for publication. Docker excludes the runtime directories and credential files as well. Empty `.gitkeep` files preserve required folders without packaging their contents.

Keep raw/processed data under `data/`, trained artifacts under `models/`, runtime diagnostics under `reports/`, control/account state under `.state/` and external uploads under `.evaluation_data/`. Store local Streamlit secrets in `.streamlit/secrets.toml`; never put real credentials in examples or source files. Ignore rules do not remove files already tracked by Git: inspect `git ls-files` before publication and review the actual source archive. The reviewed source is published at [Dhara092005/ParticleAI](https://github.com/Dhara092005/ParticleAI).

## Scientific limitations

- **Simulation only:** the official ATLAS challenge release contains simulated events and a restricted set of backgrounds. Performance on these events does not establish performance on real detector observations or other experiments.
- **No independent validation yet:** no genuinely independent labelled dataset has been supplied or scored. The original held-out test split comes from the same release; later development candidates have internal validation comparisons only. Overlap screening cannot prove scientific independence or compatible units and labels.
- **Operating-point weakness:** the original 12,000-event run has test ROC-AUC 0.894644 but recall 0.056911 at its validation-selected threshold. It misses most signal events. A higher AUC alone does not establish a useful deployed operating point; the frozen test set must not guide further tuning.
- **Limited uncertainty assessment:** small-sample weighted AMS can be unstable and is not directly comparable with the challenge leaderboard. Conditional bootstrap intervals hold the fitted model and threshold fixed; they omit selection optimism, training variation and detector/systematic uncertainty. Hypothetical stress scenarios are not measured detector uncertainties.
- **Interpretation limits:** active-model scores are uncalibrated and are not probabilities of a real Higgs discovery. SHAP describes statistical associations, can depend on correlated features and reference selection, and does not establish physical causes. A diagnostic calibration candidate is not the deployed model.
- **Research scope:** this project does not reproduce a complete detector analysis, discovery test or certification. Local accounts, background jobs and the prediction API support research workflows; public production hosting and security certification have not been established.

## Future work

Future improvements include selection-aware uncertainty assessment, weighted-learning comparisons, nested validation, physically justified systematic variations, independent evaluation data and authenticated queued training for a production service. Research tools now provide repeated-seed development runs and a training-only calibration candidate. See [methodology](docs/METHODOLOGY.md), [architecture](docs/ARCHITECTURE.md), [user guide](docs/USER_GUIDE.md) and [portfolio/CV material](docs/PORTFOLIO.md).

## Contributing

Bug reports, documentation improvements and focused code contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for a clean development setup, required checks, scientific safeguards and pull-request guidance. Routine tests use synthetic fixtures and require no CERN download or trained model.

## Attribution, references and licence

ATLAS collaboration (2014), *Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014*. [CERN record 328](https://opendata.cern.ch/record/328), DOI [10.7483/OPENDATA.ATLAS.ZBP2.M5T8](https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8).

Adam-Bourdarios et al. (2014), *Learning to discover: the Higgs boson machine learning challenge — Documentation*. [CERN record 329](https://opendata.cern.ch/record/329), DOI [10.7483/OPENDATA.ATLAS.MQ5J.GHXA](https://doi.org/10.7483/OPENDATA.ATLAS.MQ5J.GHXA).

Software: [MIT](LICENSE). Data: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The official record requests DOI attribution. Neither CERN nor ATLAS endorses this work. Source: [github.com/Dhara092005/ParticleAI](https://github.com/Dhara092005/ParticleAI).

## Validation threshold explorer

**Model Performance → Threshold analysis** provides a slider, weighted AMS and unweighted precision/recall/F1 curves, selected physical yields, a validation confusion matrix and operating-point comparisons. The saved deployment threshold and final test report remain fixed. Current genuine-data diagnostics were reconstructed from 1,800 exact saved validation event IDs and matched the original validation metrics; original model/report SHA-256 hashes were unchanged. New training runs save validation snapshots automatically under ignored `reports/validation/`.

In the recorded development run, the 0.5 reference has validation recall 0.704065, F1 0.730185 and AMS 2.644023; the saved 0.950776 threshold has validation recall 0.071545, F1 0.133333 and AMS 3.292721. These are validation comparisons, not new test results or a deployed threshold change. The raw-score production model remains uncalibrated; a diagnostic calibration candidate is available in Research tools.

## Validation uncertainty

The threshold panel now offers on-demand class-stratified event bootstrap intervals for ROC-AUC, precision, recall, F1, weighted AMS and selected yields. Choose replicate count, confidence level and seed; inspect the interval table and AMS sampling histogram; download reproducible diagnostics. The model and preview threshold are held fixed and complete event tuples are resampled together. Defaults: 1,000 replicates, 95% percentile bounds, seed 42.

These exploratory validation intervals do not account for model/threshold selection optimism, training variation or detector/systematic effects. Sparse selections and zero-width intervals are flagged. Original test results and model artifacts remain fixed. See [methodology](docs/METHODOLOGY.md) for assumptions and [user guide](docs/USER_GUIDE.md) for controls. Run `python -m scripts.verify_uncertainty` after preparing a genuine validation snapshot to verify integration and artifact integrity.

## Research tools

Open **Research tools** in the sidebar for six focused workspaces:

- **Calibration:** three-fold out-of-fold training scores fit a logistic mapping on logit scores. Compare raw/candidate validation reliability, Brier score, log loss and ten-bin ECE. The candidate is not deployed; threshold/test results are untouched.
- **Experiments:** compare validation metrics, effective parameters, sample sizes, timing and seed variation. Development batches exclude the original validation/test IDs, never score a final test partition and never promote their models. Run from the UI or `python -m scripts.development_experiments --sizes 12000 24000 --seeds 42 43 --models logistic`.
- **Data quality & drift:** compare incoming CSV data (or saved validation inputs) to the exact training reference. Inspect missingness, duplicate feature rows, training-range excursions, KS distances and quantile-bin PSI. These are descriptive screens, not universal drift alarms or evidence of predictive degradation.
- **Robustness:** validation slices by jet category, training-derived tau-pT/mass ranges, effective weighted sample sizes and hypothetical weight/input stress scenarios. Parent-partition normalization is preserved; toy scenarios are not detector systematics.
- **Research report:** generate a standalone offline HTML with configuration, measured validation/frozen-test results, session diagnostics, interactive charts, attribution and limitations. Print from a browser if a paper copy is needed.
- **Prediction API:** a bounded local service with the same schema and model as dashboard inference. No new dependencies are needed.

Genuine-data checks on 2026-12-07: calibration candidate validation Brier score **0.127987** versus raw **0.128091**, a modest improvement. Four unpromoted logistic runs completed at 12,000/24,000 events with seeds 42/43. These development comparisons do not constitute a new independent final assessment. `python -m scripts.verify_research` checks actual UI calculations, offline report creation, authenticated local HTTP predictions and frozen-artifact integrity. Runtime research/development diagnostics are ignored by Git.

## Local prediction API

```bash
python -m src.api --port 8000
```

GET `/health` is a liveness check; `/ready` returns 503 when no model is ready; `/schema` returns all 30 required features; `/model` identifies the loaded run and raw-score threshold. POST `/predict` accepts `{"events": [...]}` containing 1–1,000 objects, each with exactly those 30 numeric/null features. Use null or -999 for missing measurements. The JSON body limit is 1 MiB. Duplicate keys, nonfinite constants, booleans, unknown/missing fields and invalid jet counts are rejected. Only score, classification and threshold are returned for each event, alongside run/model identity.

Set `PARTICLEAI_API_TOKEN` in the process environment to require `Authorization: Bearer <token>` on every route except `/health`. The CLI binds only to 127.0.0.1. It is a standard-library local research server, not a public production server: no model upload, remote training, CORS or public binding is provided. Production hosting requires a reviewed serving stack, authentication/TLS, isolation, request scheduling and explicit owner approval. The local prediction API is not publicly deployed; the separate public portfolio is hosted on Streamlit Community Cloud. CI now runs the test suite inside the built Docker image as well as on the Python host.

## Project control

**Model registry:** digest-verified model cards, review rationale, explicit local activation and rollback. The original model/report files are immutable; an atomic SQLite pointer selects the active run. The current model was adopted without changing its artifact bytes. Development candidates do not acquire a final-test result when activated. Predictions and displayed reports resolve the same active registry identity; the updated API follows registry changes on subsequent requests.

**Background jobs:** Model Training and development batches now queue hidden worker jobs. Progress/results survive dashboard reloads. Cancellation occurs after a fitting/stage checkpoint. Worker recovery verifies process absence before cleaning stale locks and records interrupted work instead of retrying it silently. New UI runs and CLI runs anchored to an existing report are development-only, preserve protected evaluation exclusions, and do not replace the active model. The first legacy CLI run still supports initial project setup when no anchor exists.

**Evaluation protocol:** freeze a registered candidate, source digest, label-blind held-out event IDs, primary ROC-AUC criterion and rationale before scoring. Reservations exclude every tracked model partition and every prior reservation, and are excluded from later training. One protocol per candidate; consumption occurs before scoring and failed attempts remain consumed. Unused-by-tracked-models does not prove external independence or undo untracked EDA. The operator must attest history completeness. No new real-data protocol was reserved/consumed during implementation.

**Selection stability:** a background study varies fitting-row bootstrap, inner model selection and threshold search, then assesses disjoint outer splits of saved training only. It reports observed variation ranges, not coverage-guaranteed confidence intervals. A genuine five-repeat baseline/logistic study on up to 3,000 original training events completed; original validation/test results stayed fixed.

**Supplied variations:** assess a paired validation CSV with exact IDs, all 30 varied features and optional physical Weight, plus source/rationale/reviewer provenance. The software does not invent or certify detector uncertainties. No real detector variation was supplied or claimed.

**Access & audit:** local viewer/scientist/admin accounts, salted password hashes, failed-login throttling, eight-hour sessions, expiring/revocable API tokens and hash-linked audit records. Create your first administrator here to enable sign-in; there is no default password and accounts are not automatically enabled. Once configured, account API tokens replace the legacy shared token. `.state/` is excluded from Git/Docker/source archives. See [deployment boundaries](deploy/README.md) for private-state handling and the unexecuted TLS/rate-limit template. These local administration workflows are not exposed by the public portfolio. No security certification is claimed.

`python -m scripts.verify_control --submit` adopts the existing current model, registers saved candidates and queues actual development/stability checks. `python -m scripts.verify_control` verifies completion, audit integrity and unchanged original model/report/snapshot digests. This verification does not activate a different model, create user credentials or consume an evaluation protocol.

## Separately supplied external evaluation data

Open **Project control → Evaluation protocol → External dataset evaluation**. Freeze the registered candidate, raw-score threshold, source reference/version, primary ROC-AUC criterion and bootstrap seed before uploading. Explicitly attest prior non-use and compatible feature/label definitions. Upload a genuine labeled CSV with exactly `EventId`, `Label` (`s`/`b`) and all 30 canonical features: 20–100,000 rows, at least five per class and at most 25 MiB. No weights or extra metadata are accepted in this classification-only workflow.

Admission runs as a background job and conservatively screens all supplied feature tuples against the **entire original release** and other admitted/consumed external datasets. Fingerprints ignore local IDs and labels; normalize missing values and signed zero; and round to 12 significant digits for numerical-roundoff screening. Full-precision scoring inputs are preserved. Digest checks bind the staged CSV, reference and model/report. Passing this check does **not** certify independence, label semantics, units or detector compatibility.

An administrator explicitly queues the admitted assessment once. It is consumed before scoring, including failure or cancellation. The report includes fixed-threshold classification metrics, confusion matrix, ROC/PR data, 95% conditional class-stratified bootstrap percentile intervals (1,000 draws), acceptance criterion and provenance. Download JSON or an offline HTML report. It neither activates a model nor changes the original final-test report. Physical AMS/yields are deliberately omitted until a dataset-specific physical weight/luminosity protocol is established.

External CSVs live only under private ignored `.evaluation_data/`; protocol/audit state stays in `.state/`. Neither enters Git, Docker build context or the source ZIP. Never treat a changed citation, reordered rows or relabeled local IDs as a fresh evaluation sample. Near-duplicate/coarsely rounded events, untracked data use and domain mismatch remain operator/domain-review responsibilities. No genuine external dataset or external performance result was created during implementation. `python -m scripts.verify_external_reference` checks that an original official event is rejected as an external holdout without creating a protocol or scoring a model.
