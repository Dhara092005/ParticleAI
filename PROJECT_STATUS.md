# ParticleAI development status

## Plan
1. Inspect tools and verify CERN metadata.
2. Build configuration, downloader and scientific schema.
3. Implement leakage-safe preprocessing, models, evaluation and explainability.
4. Build nine Streamlit views and prediction workflows.
5. Add tests, CI, Docker, notebooks and documentation.
6. Install Python 3.12 dependencies, download verified official data, run a small experiment.
7. Test and launch the app; review all pages and record limitations.

## Evidence and decisions
- Workspace initially empty. Workspace-local Python 3.12.16 and all 61 pinned runtime/development packages installed successfully.
- CERN record 328 API verified: gzip 65,630,848 bytes, Adler-32 e4717bbe; 818,238 events and 30 physics features. Dataset CC0.
- Use random stratified 70/15/15 partitions, since this extended release supplies all labels; do not claim challenge leaderboard equivalence.
- Keep Weight separate; use inverse inclusion probability to extrapolate held-out weighted yields to the full release. Never use KaggleWeight for that extrapolation.
- Model choice: validation ROC-AUC; threshold: validation AMS. Final test only for selected model.
- Docker engine accessible through elevated tool execution. Final local image built successfully. No external publication authorized.

## Implemented
- Official streamed download, pinned integrity check, gzip extraction, strict 35-column release validation, real stratified sampling and official feature dictionary.
- Training-only median imputation/indicators, logistic scaling, five classifiers, optional 3-fold CV, validation selection and AMS threshold, selected-model test evaluation and atomic current artifacts.
- Classification metrics/curves, physical-weight inclusion correction, configuration/version/split tracking and exclusive training lock.
- Nine Streamlit views, real-data EDA, single/batch validation and prediction, approximate SHAP and permutation importance.
- Synthetic-only unit/integration tests; Ruff checks; locked direct/transitive dependencies with platform markers.
- Docker/Compose, GitHub Actions, two notebooks, methodology/user/architecture/data docs and portfolio/CV/interview material.
- Local Git initialized. No commits, remotes, pushes or deployment performed.

## Verification
- Official gzip downloaded: 65,630,848 bytes, Adler-32 e4717bbe verified and archive extracted.
- The complete 818,238-row release passed schema, finite-value, label, partition, weight and duplicate-ID checks through the loader.
- Python syntax compilation, Ruff lint and formatting pass.
- Windows Python 3.12.16: **28 tests passed** after fixing a Pandas Series iteration error in class-weight correction and using numerical tolerance for single/batch floating-point equivalence.
- Docker Linux Python 3.12: **28 tests passed** on the final source image. Both suites emit 14 upstream Matplotlib/Pyparsing deprecation warnings; no test failures.
- All nine views passed Streamlit AppTest checks, including calculated SHAP summary/waterfall, permutation importance and single-event prediction.
- Ten official events passed CSV parsing, batch prediction, score-range and single/batch consistency checks; verification CSVs are ignored under data/processed.
- All nine views were opened/reviewed in the browser. SHAP computation and single-event inference were exercised there; layout screenshots are saved under assets/screenshots. Fixed header overlap and misleading scalar accuracy broadcasting in the classification-report table during review.
- Streamlit launched in a hidden local process, bound to 127.0.0.1:8501; HTTP health endpoint returned `ok`.
- Docker build and Linux tests succeeded; Compose configuration validates. A temporary non-root container returned `ok` from its Streamlit health endpoint and was stopped. The local Windows dashboard also returned `ok` again after final review.
- `pip check` reports no broken requirements. Git ignore checks confirmed dataset, model, virtual environment and raw run reports are excluded. The source-only ZIP excludes these runtime artifacts and passes ZIP integrity checks.

## Actual official-data experiment
- Run: `20261205T143513998964Z`; seed 42; 12,000 events sampled from the full verified release.
- Split: 8,400 training / 1,800 validation / 1,800 test events. All five model families trained and measured.
- Selected XGBoost using validation ROC-AUC 0.882250. Validation AMS threshold: 0.950776.
- Selected-model test ROC-AUC 0.894644; PR-AUC 0.818934; accuracy 0.677222; precision 0.972222; recall 0.056911; F1 0.107527; specificity 0.999156; weighted AMS 0.619961.
- Test confusion matrix: [[1184, 1], [580, 35]]. The strict validation-selected threshold misses most signal events. The validation/test AMS gap illustrates small-sample threshold instability; this limitation is retained rather than retuning against the observed test set.
- See docs/RESULTS.md and README for measured summaries, references, scientific caveats and figures. Detailed ignored JSON preserves split IDs, all curves, actual library versions and parameters. Trusted local Joblib model is available for immediate prediction.

## Limits and remaining external checks
- Browser file-picker automation stalled before the upload could complete. End-to-end browser upload/download was not verified; the shared CSV validation, prediction and export functions passed synthetic tests and genuine official-event integration checks.
- Full-release training mode is implemented but not benchmarked in this session. The reported experiment is a development sample, not a full-data or challenge leaderboard result.
- macOS installation, exhaustive responsive/dark-theme QA and hosted GitHub Actions execution were not run. Windows and Docker Linux were tested locally. CI workflow is configured but has not been published or executed on GitHub.
- No detector systematic uncertainty model or real-detector validation. Conditional validation bootstrap intervals and a training-only simulation calibration candidate were added on 2026-12-07; they exclude selection/training/systematic uncertainty and the calibration candidate is not deployed. Feature importance does not establish physical causation. See docs/METHODOLOGY.md.
- Local Git initialized; no commits, remote repository, push or external deployment performed. Review and publication remain with the owner.

## Next steps
- Use the already-running app at http://localhost:8501; follow README to recreate the environment elsewhere.
- Before presenting a final scientific operating point, predeclare a larger-sample protocol and uncertainty assessment with fresh untouched evaluation data.
- Manually exercise the browser CSV chooser if desired, then publish only source/docs/assets after owner review. Never add ignored scientific runtime artifacts.

## UI refinement · 2026-12-05
- Replaced the initial interface with a restrained navy/white research workspace: shared navigation, compact headers, consistent metric/chart cards, quieter typography, local status and responsive spacing.
- Rebuilt the overview with direct navigation actions, a concise workflow and progressive disclosure of methodology. Grouped analysis filters and moved JSON hyperparameters into an advanced section.
- Model logic, saved metrics, dataset and scientific evaluation are unchanged. UI verification in progress.
- UI verification complete: 28 tests pass; Ruff lint and formatting pass; all nine views and expensive XAI/prediction actions pass AppTest. New overview navigation callback verified; overview and performance visually reviewed in browser. Updated screenshots saved. Scientific model/data/metric artifacts were preserved.

## Visual redesign v2 · 2026-12-05
- Replaced the previous overview with a compact navy hero, labelled vector detector schematic, inline data facts, three focused action cards and a concise methodology strip. Added a narrow icon navigation rail and consistent card/table/chart treatment across the app.
- Detector artwork is explicitly illustrative, not fabricated scientific event data. No model/data/metric changes. Verification in progress.
- Verified redesign v2: 28 tests pass, all nine views pass AppTest including SHAP/single-event inference, lint/format pass. Desktop 1280px and mobile 390px inspected with no document horizontal overflow; native navigation collapse and new overview actions reviewed. Fixed collapsed-sidebar spacing. Updated overview screenshot and source archive.

## Scientific analysis charts · 2026-12-05
- Replaced the stacked generic charts with four focused views: distributions, relationships, physics observables and event weights. Added human-readable feature names/units, full class labels, blue/green class distinction with dashed/solid lines, common histogram bins, optional class-normalized or weighted profiles, horizontal quartiles, empirical cumulative curves, a reproducible scatter sample and a configurable labelled correlation map.
- Missingness, normalization, outliers, random sampling and log-axis exclusions are explicit. Source data and model evaluation are unchanged. Verification in progress.
- Scientific charts verified: 33 automated tests pass, including analytical normalization/weighted-yield, missing-value, empirical-CDF, bounded sampling and fixed-scale correlation checks. Analysis integration checks pass for all four tabs/nine figures, weighted/raw modes, jet multiplicity, single-class and empty filters. Browser review corrected title/legend spacing; advanced controls use Chart options.
- Final scientific-analysis review complete: title/legend spacing, all four tabs, raw/weighted controls, class filtering, full-tail distributions and readable correlation labels verified. Updated screenshots saved. All 33 tests passed; the five numerical chart tests passed again after final label/layout changes. No new scientific model experiment was run.

## Validation threshold analysis · 2026-12-05
- Implemented a validation-only panel under Model Performance with exact preview metrics, AMS and precision/recall/F1 curves, selected physical yields, saved/reference/grid operating-point comparisons, confusion matrix, reset and downloadable diagnostics.
- Added verified validation-score snapshots, exact-ID reconstruction for older runs, source metric reproduction checks and automatic snapshots for future training. No threshold deployment action is exposed; original models, thresholds and test results stay fixed during exploration. Verification in progress.

### Validation threshold analysis completed

- Added validation-only threshold slider, AMS and precision/recall/F1 curves, physical signal/background yields, operating-point comparisons, confusion matrix, reset and JSON export.
- Verified 1,800 exact saved validation events against original validation metrics; model artifacts and saved evaluation reports remain byte-for-byte unchanged.
- New training runs automatically save verified validation snapshots; existing runs reconstruct only saved validation predictions.
- Verification: 52 tests passed on Windows and Linux Docker; all nine dashboard views and threshold slider/reset checks passed. Ruff checks passed.
- Remaining roadmap items include uncertainty estimates and probability calibration.

## Validation uncertainty · 2026-12-07

- Added on-demand class-stratified paired event bootstrap at a fixed validation preview threshold. The interval table covers unweighted ROC-AUC/precision/recall/F1 and physically weighted AMS/signal/background yields; an AMS replicate histogram displays percentile shading and the observed estimate.
- Controls: 200/1,000/2,000/5,000 replicates, 90/95/99% confidence and explicit seed. Defaults 1,000 / 95% / 42. Results bind to run, snapshot digest, threshold and settings; changed inputs hide stale results. JSON export includes provenance, settings, intervals, AMS replicates and limitations.
- Model/threshold selection optimism, training variation, systematics, class-prevalence uncertainty and event dependence are excluded. Sparse classes/selections and zero-width intervals are flagged. The current saved threshold selected only one validation background event; its bootstrap intervals are fragile and cannot model unseen tail events.
- Genuine saved validation check: AUC 0.882250 with 95% exploratory percentile bounds [0.866386, 0.897269]; AMS 3.292721 with bounds [1.767304, 5.802692] using 1,000 replicates and seed 42. No new test evaluation or training run occurred. SHA-256 checks confirmed both original models, both run reports and both validation snapshot files unchanged.
- Verification: 71 Windows tests passed (19 new uncertainty tests), Ruff lint and formatting passed. The initial default sandbox temporary path exceeded Windows path limits; the full suite passed using an explicitly short workspace basetemp. Real-data AppTest verified calculation, exact metrics, stale threshold/confidence handling and artifact integrity. Browser review verified the controls, interval table, sparse-tail warning, AMS histogram and export control; HTTP health check returned ok.
- Docker Linux was not rerun for this change because the Docker daemon is stopped. Prior Linux checks remain historical. Fourteen existing upstream Matplotlib/Pyparsing deprecation warnings remain.
- Updated user guide, methodology and README. Probability calibration and repeated-training-seed experiments remain future work.

## Research extensions completed · 2026-12-07

- Added a tenth Research tools view with Calibration, Experiments, Data quality & drift, Robustness, Research report and Prediction API tabs, preserving original performance/threshold/uncertainty workflows.
- Calibration: cloned three-fold training-only out-of-fold pipelines; logistic mapping on logit scores; validation reliability curves with counts, Brier score, log loss and ECE. Actual candidate Brier 0.127986643 versus raw 0.128090883; log loss 0.403018271 versus 0.403700023; ten-bin ECE 0.018742610 versus 0.020757587. These are small, conditional validation improvements; mapping not deployed and original threshold/test assessment unchanged.
- Experiments: validation-only run comparison with effective parameters/configuration fingerprints, timings, sample sizes/seeds and descriptive grouped variation. Actual batch 20261207T145429946299Z completed four unpromoted logistic runs at sample sizes 12,000/24,000, seeds 42/43. Original validation/test IDs excluded from every development partition; no final-test predictions or pointer promotion. Validation AUC mean/std: 12,000 = 0.815867/0.002840; 24,000 = 0.818980/0.005884. Runs overlap and do not establish an independent improvement claim.
- Data quality/drift: exact training reference, strict incoming CSV schema, missingness/duplicates, unweighted KS distances and training-decile PSI with explicit missingness/range excursions. No universal drift verdict or predictive-degradation claim. Incoming-source changes hide stale diagnostics.
- Robustness: saved-threshold validation slices by jets and training-derived pT/mass ranges, parent-weight contributions, effective weighted sample sizes and hypothetical ±10% weight / ±5% tau-pT scenarios. These are not detector systematics or confidence bounds.
- Reports: standalone escaped HTML with offline Plotly, configuration/dependencies, original frozen assessment, optional session diagnostics, provenance and caveats; no exported event features or split IDs. A genuine-data example report and experiment comparison CSV were generated under outputs/.
- API: local loopback-only standard-library WSGI server; liveness/readiness/schema/model/predict endpoints, numeric/null 30-feature schema, duplicate-key/nonfinite rejection, 1,000-row/1-MiB limits, optional bearer token, shared inference, no input logging or uploaded model code. Actual authenticated loopback HTTP predictions matched dashboard inference; persistent local /ready returned true on port 8000. This is not a public production server and nothing was published/deployed externally.
- Verification: 96 Windows tests passed (25 research/API additions). After configuration-grouping changes, all 25 research/API tests passed again. Ruff lint/format pass. All ten views and SHAP/single-event inference passed AppTest. Real-data research UI, offline HTML and HTTP transport checks passed; six original model/report/snapshot SHA-256 hashes stayed unchanged. Desktop 1280px and mobile 390px inspected; no document horizontal overflow at 390px. Calibration and robustness results reviewed in browser. Full browser CSV chooser remains unverified.
- CI now runs tests inside the built Docker image. Linux Docker rerun was unavailable because the daemon is stopped; no hosted CI or public deployment occurred. Existing 14 upstream Matplotlib/Pyparsing warnings remain. Source archive refreshed after checks.
- Remaining scientific work requires domain choices/evidence: physically justified detector systematics, selection-aware/nested uncertainty assessment, independent final evaluation data and real-detector validation. Production internet hosting requires a reviewed serving stack, authentication/TLS, isolation/queues and explicit owner approval. These limits are retained rather than implying scientific or production certification.

## Project control and lifecycle · 2026-12-07

- Added an eleventh Project control view: Model registry, Training jobs, Evaluation protocol, Selection stability, Supplied variations and Access & audit. Existing research, prediction and threshold workflows remain available.
- Registry: verified model/report/snapshot digests, model cards, review rationale, explicit activation/rollback and atomic SQLite active/previous pointers. Adopted the existing XGBoost run 20261205T143513998964Z; no other model was activated. Per-run and legacy original scientific artifacts remain byte-for-byte unchanged. Prediction/report resolution follows the registry; development activations show validation-only results without fabricated final-test values. Explainability now reconstructs exact saved event IDs for protected-pool development runs too.
- Queue: hidden worker, persistent status/progress/results, single-worker lease/heartbeat, ten-job pending limit, owner/admin cooperative cancellation, proven-dead lock cleanup and interrupted history. Model Training and development batches queue candidates rather than blocking the UI. CLI runs anchored to an existing report default to protected development; first-run legacy setup remains available. New candidates register without automatic activation.
- Evaluation: preregistered source/model/report digests, primary ROC-AUC criterion, operator rationale/history attestation, label-blind reservation outside all tracked partitions, protection in later training and one protocol per candidate. Consumption precedes scoring, including failure. Synthetic tests verify exclusion/single-use/fail-closed behavior. No actual evaluation protocol was reserved/consumed; software does not certify external independence or complete history.
- Stronger variability assessment: repeated fitting-row bootstrap with disjoint inner model/threshold selection and outer assessment, entirely within saved training. Actual five-repeat baseline/logistic study on 3,000 original training events completed in the worker: mean outer AUC 0.814659, standard deviation 0.008479; mean AMS 1.375474, standard deviation 0.845459; selected-threshold standard deviation 0.154714. These are descriptive variation results for an alternate training protocol, not confidence guarantees or a comparison against original final-test performance.
- Supplied-variation workflow: exact validation ID alignment, 30 varied features, optional physical weights, source/rationale/reviewer attestations, digest/provenance and frozen-threshold comparison. Invalid/extra/test IDs and invalid weights fail closed. No actual domain-supported detector variation was supplied or invented. Changing input/provenance hides stale assessments.
- Access: optional local accounts with salted PBKDF2-HMAC-SHA256 hashes, viewer/scientist/admin roles, five-failure throttling, eight-hour sessions, last-admin protection and expiring/revocable digest-stored API tokens. With accounts configured, the API rejects legacy shared tokens and audits route/status/account without feature/credential logging. Account setup was not enabled: the owner must choose their administrator password; none was generated. Local-owner mode is labelled.
- Private control state under .state/ is excluded from Git and Docker build context. Added hash-linked audit exports and unexecuted TLS/rate-limit reverse-proxy template/deployment boundaries. No public hosting, real TLS configuration or security certification was performed.
- Actual worker verification: development job a212a2ad84e94fd599527cecce1073c0 (1,000-event baseline, seed 2026) and stability job 4d0d3d1769af4b7fa13d76548827194a both completed. Six original model/report/snapshot SHA-256 digests and the active run remained unchanged; audit chain verified. Updated API restarted and returned the original XGBoost identity on port 8000; dashboard health remained ok on 8501.
- Verification: 108 Windows tests pass, including lifecycle/rollback/live API pointer behavior, development-view regression, credentials/roles/lockout/tokens, dead-worker recovery/cancellation, protected training, one-use evaluation and supplied-variation alignment. Ruff lint/format pass. All eleven dashboard views plus SHAP/single-event inference passed AppTest; original threshold slider/reset/integrity verification passed again. Browser review verified registry/control navigation, completed jobs, actual stability tables and empty account setup without creating credentials. Existing 14 upstream deprecation warnings remain. Linux Docker/hosted CI and the TLS template were not executed in this update.
- Updated source archive excludes scientific runtime data, models and private control/account state. Remaining scientific/hosting work needs external evidence or configuration: genuinely independent source data/history, physically supported detector variations, full nuisance-parameter inference and reviewed real TLS/production infrastructure. No unsupported claims replace these requirements.

## External evaluation onboarding · 2026-12-07

- Added External dataset evaluation inside Project control → Evaluation protocol. Candidate/source/version, raw-score threshold, AUC criterion, bootstrap seed and operator attestations freeze before file upload. Candidate labels now show model family/run/review status and default to the active run when available.
- Strict private CSV admission: exactly EventId/Label and canonical 30 features, 20–100,000 rows, 25 MiB, unique nonnegative integer local IDs, both s/b classes with at least five per class, valid finite measurements and jet counts. Weights/extra metadata and repeated canonical feature tuples are rejected. Staged full-precision round-trip CSVs are stored only under ignored .evaluation_data/.
- Background admission screens canonical feature fingerprints against the entire original release and all other admitted/consumed external datasets. IDs/labels are excluded; -999/NaN, signed zero, little-endian numeric bytes and 12-significant-digit roundoff are normalized for SHA-256 screening. Exponent scaling is clipped to ±300 for extreme values. Scoring inputs are not rounded. Digest-bound screening does not certify external independence, units, labels, near-duplicate detection or detector compatibility.
- Administrator-scoped background scoring consumes once before inference, including cancellation/failure. Frozen model/report/data/reference digests and method version are checked. Candidate/threshold are not refitted or optimized. Reports contain unweighted classification metrics, confusion matrix, ROC/PR data, a predeclared criterion result, and 95% conditional percentile intervals from 1,000 class-stratified paired event draws. External AMS/yields are omitted without a physically justified external weight/luminosity convention.
- Added escaped standalone offline HTML and JSON exports with provenance/caveats, excluding raw input features/IDs/private fingerprint lists. New queue permissions separate scientist admission from administrator scoring. Consumed/reused datasets and changed citation/row order/local IDs cannot bypass canonical overlap checks. Private evaluation data is excluded from Git/Docker/source archives.
- Verification: 127 Windows tests passed (19 external additions), Ruff lint/format pass. Tests include source/reused-external overlap, fingerprint normalization, schema errors, tampered model/data/reference digests, consumed retry refusal, roles/state binding, worker admission/scoring, HTML escaping and an isolated Streamlit freeze-before-upload form. All 19 external tests passed again after adding frozen method-version checks. Browser review verified the expanded form, empty source/provenance fields and unchecked attestations without submitting a real protocol or uploading data.
- Genuine negative control scanned all 818,238 original ATLAS events and rejected a known original event as an external holdout. No external protocol/dataset/result was created by this check and no model was scored. Prior registry/worker audit verification again confirmed the active original XGBoost run and six original model/report/snapshot digests unchanged. No accounts, evaluation holds, model activation, external publication or real-detector claims were introduced.
- Updated README, user guide, methodology, architecture and deployment/private-data notes. Linux Docker/hosted CI were not rerun; existing 14 upstream Matplotlib/Pyparsing deprecation warnings remain. Source-only archive refreshed. Real external evaluation still requires genuine user-supplied data and substantiated source/label/unit/non-use evidence; none is invented for demonstration.

## About page wording · 2026-12-07

- Replaced the local-repository/unconfigured-remote sentence with planned GitHub publication wording and a note that the repository link will be added after publication. No repository URL was invented and no Git push/publication was performed.

## Expanded About page · 2026-12-07

- Added project purpose, data/input/model facts, three capability cards, expandable workflow/scientific limitations/technology details, dataset/community credits, planned GitHub publication, package-sourced version and separate MIT software/CC0 data licenses. Preserved independent-project/non-affiliation context without adding an unconfirmed author identity or repository URL. No scientific artifacts or model behavior changed.
- Verification: 127 tests pass; Ruff lint/format pass. Targeted About AppTest verified rendering, three fact cards and the GitHub publication note with no app errors. Source-only archive refreshed.

## End-to-end demo check · 2026-12-07

- Browser verified data exploration and validation, scientific distribution rendering, saved performance, single-event classification with a rendered SHAP waterfall, batch CSV upload/classification/download, evaluation JSON export and standalone research HTML export. The previous browser CSV-upload gap is now closed: eight exact original training events from verified official ATLAS data were used, with all 30 features and EventIds retained. No synthetic demonstration events or new training/evaluation run was introduced.
- Fixed the batch download triggering a Streamlit rerun that cleared its displayed results. The download now ignores reruns; a second browser upload/classification/download confirmed that the result table and download control remain visible.
- Both downloaded prediction CSVs match the eight inputs and expected labels/threshold; scores agree within float32 CSV precision. The downloaded evaluation JSON equals the original saved report, and the standalone HTML contains the correct run and frozen final assessment. All six original model/report/validation artifact hashes and the active original run remain unchanged. Detailed local verification is recorded under ignored reports/research/demo-check.json.
- Verification: all eleven views plus SHAP summary/waterfall/permutation and single-event actions passed AppTest. Ruff lint/format pass; 127 tests pass with 14 existing upstream deprecation warnings. The first pytest invocation encountered Windows long temporary-path failures; rerunning with an explicit shorter workspace basetemp passed. No public deployment, model activation, credentials or independent external evaluation was performed. The saved threshold still has low signal recall, as correctly labelled by the dashboard.

## Validation recall operating points · 2026-12-08

- Reviewed only the verified original 1,800-event validation snapshot. Added exact empirical 50%/80%/90% recall targets with inclusive score ties, preview buttons, false-positive rates/counts and target provenance in downloadable diagnostics. Targets select the highest feasible score cutoff; they do not guarantee future recall or maximize AMS. Original quantile-grid F1/AMS alternatives retain explicit grid labels.
- Original saved threshold: validation recall 7.15%, one false positive, AMS 3.292721. The 50% target yields recall 50.08%, 64 false positives, AMS 3.032765; 80% yields 80.00%, 214, AMS 2.380323; 90% yields 90.08%, 422, AMS 1.889620. Updated measured results and user guide; exact local diagnostics are under ignored reports/research/threshold-recall-review.json. No candidate threshold was deployed or recommended without an objective/background budget.
- Verification: 135 tests pass, including tied-score feasibility/minimal-background properties and invalid targets; Ruff lint/format pass. Genuine-data Streamlit integration exercised the slider, all three exact recall previews, metrics and reset, confirming six frozen model/report/snapshot digests unchanged. Existing 14 upstream warnings remain. No training, new test predictions, model activation or publication occurred. The source-only archive was refreshed.

## Tuned candidate study · 2026-12-08

- Completed four predeclared queued development training jobs: total samples 24,000/48,000 × seeds 42/43, with logistic regression, random forest and XGBoost compared on matched partitions within each run. Three-fold training-only AUC tuning selected logistic C or tree depth. Original validation/test IDs were excluded before sampling. Samples include training/validation/unscored test allocations; no new final-test scores were calculated.
- XGBoost was selected by validation AUC in all four runs: 0.910518 / 0.905867 (24k, seeds 42/43), 0.896813 / 0.907696 (48k). Its validation AMS/recall varies; larger samples are not consistently better. Different/overlapping holdouts and validation selection preclude a direct improvement claim against the original model or an independent generalization guarantee. Detailed configuration/results and limitations are in docs/RESULTS.md; ignored plan/job/result records and comparison CSV are under reports/development and reports/research.
- Four XGBoost artifacts registered as unpromoted candidates. Verified every original validation/test ID absent from every new partition, no final-test assessment/promotion, registered artifact digests valid, all six original model/report/snapshot hashes unchanged and original active pointer preserved. Research Tools, Project Control and comparison loading passed Streamlit integration checks. No application code changed in this study; the prior 135-test result remains the latest full suite. Source-only archive refreshed; no publication, account setup or independent external evaluation performed.

## Candidate threshold review and external freeze · 2026-12-08

- Extended external evaluation onboarding with per-candidate comparison of saved AMS and empirical 50%/80%/90% recall thresholds, exact validation precision/recall/false-positive counts/rates/AMS, selectable threshold objective and a downloadable draft review. Candidate changes refresh the comparison. Reviewing/downloading does not freeze a protocol, activate a model or inspect external labels.
- New external protocol version 2 binds the selected validation-derived threshold, objective, model/report identity, snapshot digest and observed metrics before upload. Scoring reconstructs this selection before inference, uses the frozen override consistently for classification/bootstrap, and leaves deployment/model files untouched. Changed selection/snapshot/threshold fails the consumed assessment. Original version-1 saved-threshold protocols remain supported. Primary external acceptance remains ROC-AUC; recall targets are not external recall guarantees. Existing one candidate/source/version restriction still prevents threshold changes from treating the same assessment as fresh.
- Generated genuine draft reviews for all four tuned candidates under ignored reports/research/candidate-threshold-reviews.json. Verified the six original artifact hashes and active run unchanged; no real external protocol, dataset or score was created. Candidate/threshold choice and genuinely independent data with substantiated provenance remain operator inputs; no attestations were invented or submitted.
- Verification: 144 tests pass, including nine added cases for frozen override scoring without model changes, threshold/selection/snapshot tampering, legacy protocol support and unsupported objectives. The isolated UI test selects a recall objective and freezes before upload; genuine-data AppTest checks all four candidate selectors/recall previews with empty attestations and no new protocols. Ruff lint/format pass; existing 14 upstream deprecation warnings remain. User guide/architecture and source-only archive updated. No public deployment or independent assessment claim was introduced.

## README workflow diagram · 2026-12-08

- Replaced the initial linear architecture diagram with a Mermaid project workflow covering verified official data, protected development splits, training-only preprocessing/tuning, validation model/threshold comparisons, candidate registration, explicit review/activation, validated single/batch inference and optional frozen independent assessment. Added validation diagnostics/report exports and explained the original frozen test assessment separately from later unscored development partitions.
- Documented the current active model, four unpromoted tuned candidates and the absence of independent external data. Kept the repository layout under Architecture. Checked the diagram block structure, three workflow groups and balanced Markdown fences; Ruff lint/format pass. This documentation change does not alter scientific artifacts or model behavior. Source-only archive refreshed.

## Supplied README workflow image · 2026-12-08

- Copied the user's supplied mermaid-diagram.png unchanged to assets/workflow.png and replaced the inline Mermaid block in the README workflow section with this image. Added descriptive alt text and a relative full-size link so the diagram remains portable in GitHub and the source archive. Preserved the surrounding scientific safeguards and current-status text.
- Verified the source/copy SHA-256 match, PNG signature and README relative reference. No application or scientific behavior changed. Source-only archive refreshed.

## Source package exclusion review · 2026-12-08

- Audited the source ZIP and Git-eligible file list: scientific runtime trees contain only empty .gitkeep placeholders; no datasets, trained binaries, environment, private state or uploaded evaluation data were present. Both notebooks contain zero saved output cells. A known private-key/token signature scan found no matches in archived file contents; this is a bounded signature check, not a guarantee against every possible secret.
- Strengthened Git/Docker exclusions for alternate environments, notebook checkpoints, Streamlit secrets, credential JSON, private-key containers, local databases and serialized model files. Git now excludes every data/models/reports file except directory placeholders, covering new runtime subdirectories too. Verified 23 prospective private/runtime path probes are ignored while 11 public source/config/asset/placeholder paths remain eligible. Git currently has no tracked files, so no previously tracked private files needed removal.
- Hardened the local archive builder to apply git check-ignore --no-index even to tracked files and reject symlinks/resolved paths outside the project. Local scientific/runtime files were retained on disk. Updated README private-file guidance and stale test/browser-upload verification wording. No commit, push or publication occurred. The refreshed archive and separate package audit record are under outputs/.

## Pushed-code CI investigation · 2026-12-08

- The first GitHub Actions run for source commit 94261df passed installation/lint/format, then failed one test (143 passed): the supposedly isolated external-protocol form test launched the full dashboard, which requires a local saved report before rendering Project Control. Scientific models/reports are intentionally absent in a clean clone. Reproduced the exact StopIteration failure using only archived tracked source, without scientific runtime files.
- Fixed the test to render the real external form directly with its temporary synthetic registry, including an isolated active-run resolver. It still exercises recall selection, explicit freeze, frozen provenance and absence of uploads; it no longer depends on local model files or unrelated dashboard navigation. No application/scientific behavior changed.
- Verification before push: targeted test passes; all 144 tests pass in a clean source copy with no saved models/control database, alongside Ruff lint/format and diff checks. Existing 14 upstream deprecation warnings remain. All six original scientific artifact hashes remain unchanged. The updated GitHub run will verify Linux host tests and Docker build/container tests after publication.

## GitHub Actions runtime warning · 2026-12-08

- Commit 1f41118 completed GitHub Actions successfully: 144 Linux-host tests passed, Docker built successfully, and 144 container tests passed. The single Actions warning concerned Node.js 20 deprecation in actions/checkout@v4 and actions/setup-python@v5; it was separate from the 14 upstream Python dependency deprecation warnings.
- Updated checkout and setup-python to v6 after verifying both official tagged action manifests use node24. Kept Python 3.12, pinned dependencies, lint/format, host tests, Docker build and container tests unchanged. Local workflow parsing, Ruff and diff checks pass; the pushed workflow run verifies runtime compatibility and removal of the Actions warning. No application or scientific behavior changed.

## Portfolio and v1.0.0 release preparation · 2026-12-08

- Commit 5970455 passed the complete GitHub workflow with zero Actions warnings, 144 Linux-host tests and 144 container tests. Updated README/About with the published repository URL, corrected stale unpublished/CI/legacy-pointer wording and clarified that recorded local models/candidates are excluded from a fresh source checkout.
- Added CHANGELOG.md with v1.0.0 scope, setup, source exclusions and known scientific/dependency/hosting limitations; updated docs/PORTFOLIO.md to eleven views, current capabilities, measured results/caveats and copy-ready CV text. No external CV/profile was edited or published.
- Local verification: 144 tests pass, Ruff lint/format and diff checks pass, About AppTest verifies the published link, and README/release/portfolio relative file links resolve. Fourteen existing dependency deprecation warnings remain. Source package stays free of datasets, models, environments and private state. Release publication will target this prepared source after its GitHub CI succeeds; it introduces no model activation, independent assessment or public app hosting.

## Full tracked-file verification · 2026-12-08

- Tested published/tagged commit 53927dc: all 109 tracked files checked by type, including compilation of 61 Python files and code in both notebooks; JSON/YAML/TOML parsing; all 12 Markdown files' local file links/fences; 13 raster images; SVG XML; CSV structure and all 30 physics/five metadata dictionary entries; requirement syntax; runtime exclusions; and source ZIP inventory, CRC and content. Nginx/CSS received structural checks, with CSS additionally exercised through dashboard rendering. No application code changes were needed.
- Full local suite: 144 passed, Ruff lint/format pass and pip check reports no broken requirements. All seven genuine-data runtime scripts passed: eleven dashboard views plus SHAP/single inference, scientific chart controls, exact recall/threshold previews, uncertainty/stale-result protection, research calculations/HTML/authenticated HTTP predictions, lifecycle/audit integrity and full-release overlap rejection. The first HTTP attempt hit sandbox WinError 10013; a network-enabled loopback retry passed. All six original scientific hashes and the active pointer remain unchanged. No new experiments, final-test predictions, model activation or external protocol were introduced.
- Confirmed GitHub run 48082242676 passed 144 host tests, Docker build and 144 container tests with zero Actions warnings. Fourteen existing upstream Python deprecation warnings remain. Detailed report: outputs/ParticleAI-all-files-check.json; local runtime details under ignored reports/research/all-files-runtime-checks.json. These verification notes are local and do not alter the published v1.0.0 tag or uploaded release asset.
- Scope limits: notebooks were compiled/validated, not executed to retrain; CLI download/training entry points were compiled and their behavior covered by tests rather than invoking new scientific runs. The certificate/domain placeholder Nginx template was not deployed or nginx-tested. External websites/heading anchors and cross-browser rendering were not exhaustively certified. No test suite proves absence of every possible defect.

## Presentation-content cleanup · 2026-12-08

- Removed the optional recording guide and its links from the current README, portfolio copy, changelog and release description at the owner's request. Kept scientific documentation, measured results, workflow diagram and portfolio text. No video file was ever tracked or uploaded to the repository/release.
- Updated the public release description to link current documentation on main. Existing commits, the v1.0.0 tag and its historical source archives remain unchanged; this is a normal deletion commit, not a history rewrite or permanent archive purge. The refreshed local source package excludes the removed guide.
- Verification: 144 local tests pass with the same 14 upstream warnings; Ruff lint/format and diff checks pass, remaining local documentation links resolve and no video files are tracked. No application, model, scientific result or credential was changed.

## README gallery, scientific limits and contributing guide · 2026-12-10

- Organized four existing verified local screenshots into a captioned README gallery: dashboard, scientific analysis, frozen model performance and single-event prediction. Disclosed historical layouts, local-only operation and uncalibrated scores; no new images, events or measurements were fabricated.
- Expanded the scientific limitations to explicitly cover simulation-only scope, absent independent validation, the original low-recall operating point, conditional uncertainty assumptions, associative SHAP and research hosting boundaries.
- Added CONTRIBUTING.md with clean Python 3.12 setup, pinned dependencies, synthetic-only routine checks, scientific safeguards, private-file rules, bug reports and pull-request guidance. Linked it from README and recorded these additions under Unreleased without altering the historical release.
- Verification: local links and Markdown fences resolve; all four displayed image files pass image integrity checks and were visually inspected. Ruff lint/format and diff checks pass. The initial test run failed because sandbox temporary filenames exceeded Windows path limits; rerunning with a short dedicated --basetemp directory passed all 144 tests in 83.91 seconds with the same 14 upstream deprecation warnings. Documented that workaround for contributors. No application behavior, model, evaluation protocol or scientific result changed.
