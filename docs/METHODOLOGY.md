# Scientific methodology

## Prediction task

Learn a binary mapping from 30 reconstructed features to simulated Higgs-to-tau-tau signal (`1`) versus background (`0`). The full CERN release has all labels, so use a new seeded stratified 70/15/15 split rather than pretending to reproduce the original hidden-label challenge. Stratification approximately preserves the class fraction in each split.

## Leakage prevention

Identifiers, labels, weights and historical partition fields never enter the estimator. Convert `-999` to missing; fit a median imputer with missing indicators on training data only. Retain all-missing features consistently. Logistic regression also uses training-fitted standard scaling because differently sized units otherwise affect its regularization. Tree models do not require scaling. Pipelines place preprocessing inside each cross-validation fold.

Five models are supported: prior-probability dummy baseline, logistic regression, random forest, classic gradient boosting and histogram-based XGBoost. Hyperparameters come from YAML or UI JSON. Optional 3-fold stratified training-only grid search explores regularization for logistic regression or tree depth. This intentionally compact search is suitable for development, not an exhaustive optimizer. Training uses unweighted rows; the physical weights are kept exclusively for scientific yield evaluation. This decision should be compared with weighted learning in future work, using training-only weights and a predeclared selection rule.

## Selection and evaluation

Select the candidate with highest validation ROC-AUC, a threshold-independent discrimination measure. For each candidate, select a classification threshold maximizing AMS on 201 validation score quantiles (plus boundary cases). Precision, recall, F1, accuracy, specificity, ROC-AUC, trapezoidal PR-AUC and confusion matrices are unweighted and explicitly distinct from scientific weighted AMS. PR-AUC here is area under the precision-recall curve, not average precision.

Only the selected model receives final test evaluation. Do not refit on validation before testing because that would change the score distribution used to choose the threshold. This leaves 30% unused for fitting by design. Repeated adaptive runs against the same test split can compromise independence; freeze the analysis before final reporting, and seek new untouched data for substantive later changes.

## Weighted AMS

Use the official definition:

`AMS = sqrt(2 * ((s + b + 10) * log(1 + s/(b + 10)) - s))`.

`s` is the sum of physical weights for true signal selected as signal, and `b` the equivalent for background. The background regularizer is fixed at 10 and the logarithm is natural. Zero selected yields return zero; invalid negative or nonfinite yields are rejected.

In a random subset, the weights must represent the intended full luminosity rather than merely the small subset. For each class c, use `Weight_i * N_c / n_c`, where N_c is the full release class count and n_c the evaluation-partition class count. This is inverse inclusion probability weighting for the class-stratified sample and split, including allocation rounding. It is not normalization of weights to sum to one. The full-release counts only establish sampling probabilities; no held-out outcomes or scores affect fitting or threshold choice. Use `Weight`, not `KaggleWeight`.

Small samples with highly variable weights may produce unstable or optimistic validation AMS. The dashboard labels the convention. Results are not directly comparable to a challenge leaderboard using its own partitions and normalization. AMS here is an approximate sensitivity metric, not a discovery claim; the conditional validation bootstrap below is not a full statistical inference or systematic uncertainty model.

## Explainability

Model-agnostic permutation SHAP explains the full preprocessing and prediction pipeline in signal-score space, using up to 40 training background events and configurable held-out event samples. A minimal permutation budget makes it approximate; correlated physics features may share attribution ambiguously. A waterfall explains one event and a beeswarm summarizes sampled contributions. Permutation importance measures validation ROC-AUC decrease after shuffling a feature, with three repeats. Explanations use training/validation rows reconstructed from the saved run's seed and sample, never the final test set for subsequent tuning.

Feature importance is association with model output, not proof of physical causation. Model scores are uncalibrated classifier outputs, not verified probabilities of real Higgs production.

## Reproducibility

Persist configuration, seed, split event IDs, selection rule, threshold, timings, Python version, metrics and curves in a uniquely timestamped report. Persist the fitted pipeline and threshold together under the same run ID; `best.joblib` is the convenient current selection. `requirements-lock.txt` captures the tested full dependency closure; `requirements.txt` pins direct dependencies. Exact floating-point results can still differ by operating system and CPU/library implementation. Joblib is only safe for trusted local artifacts.

## Validation-only operating-point diagnostics

The threshold panel is exploratory and separate from the frozen experiment assessment. It accepts only the selected model's recorded validation event IDs. Older runs are reconstructed by streaming the official CSV, retaining only those feature rows and restoring their saved order. Full-release class-label counts establish sampling inclusion probabilities as in the original experiment. No train/test feature row is passed to the inference call. Partitions must be disjoint; labels, scores and weights are checked; original validation AUC, confusion matrix and threshold-specific metrics must reproduce before a snapshot is saved.

For new runs, validation scores are saved directly after selection. The immutable snapshot's CSV digest, experiment identity and exact validation IDs are verified on read. Interacting with the panel loads only this snapshot and the saved report; it does not load the raw dataset or model. Comparisons use validation data only and cannot overwrite the selected threshold or test results. Prospective experiments should preregister their objective and reserve fresh untouched evaluation events before model development continues.

The grid evaluates 201 score quantiles, the saved threshold, 0.5, boundary values and an explicit all-rejected endpoint. All prediction decisions use score >= threshold. Precision, recall and F1 use event counts, while s/b use inverse-inclusion-corrected physical weights. A validation F1 maximum is an illustrative alternative objective, not a deployment decision. AMS threshold estimates can be unstable for small weighted samples; repeated-training-seed assessment and calibration remain future work.

## Conditional validation bootstrap

The verified validation snapshot is the sole event input. Within each binary class independently, draw n_c events with replacement from its n_c observed rows. The event tuple (label, score, evaluation weight) is resampled together. Class counts remain constant, so the existing N_c/n_c physical weight factors are unchanged; weights are not normalized to sum to one or used as sampling probabilities. Precision/F1 condition on this observed class mixture. The fitted pipeline and preview threshold remain fixed; no model is loaded, refitted or reselected and no threshold is optimized in a replicate.

Use a seeded NumPy default_rng generator, 200–5,000 replicates (default 1,000), and equal-tail percentile bounds at (1-confidence)/2 and 1-(1-confidence)/2 with linear quantile interpolation. Report observed estimates separately from bootstrap standard deviations (ddof=1). ROC-AUC is unweighted and threshold independent; precision/recall/F1 are unweighted; yields and AMS use the physical evaluation weights and b_r=10. All-rejected classification metrics use the existing zero-denominator convention. Both classes must exist in the source snapshot and remain present in every replicate. No new dependencies are required. See the [SciPy description of paired and percentile bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).

Intervals are exploratory and conditional on the fitted model, fixed threshold and observed class counts. Model/threshold selection already used these validation events, so the bootstrap does not correct selection optimism or estimate training/search variability. It does not account for detector/systematic uncertainty, uncertain class prevalence, event dependence or finite-population sampling effects. Percentile intervals are approximate and may have poor coverage near boundaries or with sparse/high-weight selections; no coverage guarantee is asserted. Warnings identify fewer than 20 source events in a class, fewer than 10 selected events in a class, and degenerate intervals. Zero-width intervals cannot establish zero uncertainty; unseen tail events cannot be generated by resampling. A fresh, predeclared independent evaluation protocol is needed for new final scientific claims.

The UI binds results to run ID, snapshot digest, exact threshold and all bootstrap settings; stale results are hidden. Exports include provenance, settings, intervals, AMS replicates and limitations. Neither original model artifacts nor experiment/test reports are modified.

## Calibration candidate

Clone the selected estimator pipeline and obtain three-fold stratified out-of-fold scores using only exact saved training events. Imputation/scaling are fitted separately inside each fold. Clip scores to [1e-6, 1-1e-6], transform to logits and fit logistic regression (C=1e6) against training labels. Apply that mapping to the selected frozen model's validation scores. Validation labels are used only for diagnostics, not fitting the mapping. Report unweighted Brier score, log loss, and absolute calibration error weighted by count across ten fixed equal-width score bins; empty bins are omitted. Reliability plots retain bin counts in tooltips.

This is a candidate diagnostic, not model promotion. Selection of the underlying model/hyperparameters already used validation; optimism remains. Cross-fitted models see fewer training events than the frozen selected model, so score distributions may differ. Calibration is conditional on the simulation class mixture and is not guaranteed to improve any metric or establish real-detector probabilities. The original raw-score threshold is not applied on the candidate score scale. See [scikit-learn calibration examples](https://scikit-learn.org/stable/auto_examples/calibration/plot_calibration.html).

## Development experiments

Predeclare sample sizes/seeds/models in a batch manifest, reserve original validation and test IDs, then sample the remaining release stratified by class. Use the existing 70/15/15 partitioner; the development test partition is an unused holdout and is never scored. Fit/compare models and choose thresholds on development train/validation only. Save uniquely identified models, validation snapshots and reports, with scope development_only, test=null, test_evaluated=false and promoted=false. best.joblib/latest.json stay fixed. Failure retains completed runs and records batch status. Per-run training locks exclude simultaneous fitting operations.

Comparisons contain validation results only. Group summaries match scope, sample size, model and an effective-configuration fingerprint excluding random_state; seeds/runs and descriptive mean/std are reported. Runs may overlap and are not independent confidence replicates. Weight extrapolation retains full-release class scales for development comparisons despite the protected-event pool restriction; these scores are development sensitivity diagnostics, not a new unbiased final physical assessment. Independent preregistered evaluation data is still needed before promoting substantive changes. Full-release default training remains available but was not benchmarked in this update.

## Feature quality, drift and robustness

Missing values are NaN/-999. Strict canonical feature/finite-value/jet-count checks run before prediction and monitoring. Drift uses the exact training reference: unweighted two-sample KS distance, and population stability index (PSI) from training-derived decile cutpoints with infinite outer bins and additive 1e-6 smoothing followed by normalization. Missing fractions and excursions beyond observed training extrema are reported separately. All-missing features produce null distribution statistics. No p-values or universal pass/fail thresholds are asserted: ties, class-mixture changes, sample size and event dependence complicate interpretation. Shift alone does not establish predictive degradation. See [SciPy KS documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html).

Validation robustness uses disjoint jet categories and training-derived tertiles of tau-pT/visible mass plus missingness groups. Every subgroup retains parent validation evaluation weights; its yields are contributions, not renormalized full-release subgroup estimates. AMS is not additive across groups. AUC is null for one-class slices and recall is null with no true signals. Effective sample size is (sum w)^2/sum(w^2), also shown after selection. Zero weights give zero effective size.

Sensitivity scenarios multiply all validation weights by 0.9/1.1 and separately shift tau-pT by ±5%, keeping the frozen model/threshold. The latter does not coherently update correlated features. These are explicitly hypothetical stress checks, not ATLAS detector systematics, physical nuisance parameters or uncertainty bounds. None uses final test scores or retunes the threshold.

## Frozen external classification assessments

A source/version, registered candidate digests, frozen raw-score threshold, ROC-AUC acceptance criterion and bootstrap seed are declared before upload. The operator attests prior non-use and compatible units/signal/background semantics; software cannot verify those scientific claims. CSV admission requires precisely EventId/Label and the canonical 30 numerical inputs, finite/valid measurements, unique nonnegative integer local IDs, both classes and at least five events per class. Bounds: 20–100,000 rows / 25 MiB. There are no uploaded models or executable formats.

Admission fingerprints all supplied events against every event in the original reference release, not merely the original train/validation/test sample. It also checks other admitted or consumed external assessments. Labels, weights and dataset-local IDs are excluded from fingerprints. Numerical tuples normalize -999/NaN, signed zero, little-endian float encoding and 12-significant-digit roundoff (exponent scaling clipped to ±300 for extreme finite inputs). Fingerprints use SHA-256. Only screening tuples are rounded; inference retains round-trip parsed full-precision values. This conservative canonical match rule may reject extremely close tuples; it does not reliably identify larger rounding changes, near duplicates, correlated events or other unknown sources. No independence certification is asserted.

The private staged CSV and original reference are digest-bound. A successful admission permits one explicit administrator-scoped worker assessment. Status changes to running_consumed before model inference; digest/parse/scoring/bootstrap failures or cancellation after that point remain consumed. Changing citation/row order/IDs does not legitimize reusing already admitted event tuples. No calibration, model fitting, threshold optimization, promotion or original-test update occurs.

Report unweighted ROC-AUC, trapezoidal PR-AUC, accuracy, precision, recall, F1, specificity, confusion matrix and ROC/PR arrays. At the frozen threshold, 1,000 paired event draws within each class preserve the observed class counts. Two-sided 95% equal-tail percentile bounds are reported for ROC-AUC/precision/recall/F1 at the predeclared seed. They are conditional sampling approximations, not detector systematics or coverage guarantees; sparse/boundary metrics can be degenerate. Physical weights are not accepted here: external AMS/yields require a separately justified luminosity/inclusion convention and are therefore omitted. An external classification report is not evidence of Higgs discovery or real-detector validation.
