# Measured development experiment

Run `20261205T143513998964Z` on Python 3.12.16, seed 42.

Official ATLAS release: 818,238 events. Stratified experiment sample: 12,000; train/validation/test sizes: 8,400/1,800/1,800.

## Validation comparison

| Model | ROC-AUC | Accuracy | F1 | Weighted AMS | Training seconds |
|---|---:|---:|---:|---:|---:|
| baseline | 0.500000 | 0.341667 | 0.509317 | 1.037934 | 0.065 |
| logistic | 0.811359 | 0.748333 | 0.660674 | 2.288821 | 0.221 |
| random_forest | 0.874863 | 0.822222 | 0.711712 | 3.124750 | 0.952 |
| gradient_boosting | 0.879997 | 0.817778 | 0.694600 | 3.260053 | 6.842 |
| xgboost | 0.882250 | 0.682222 | 0.133333 | 3.292721 | 0.258 |

## Selected model · independent final test

Selected by validation ROC-AUC: **xgboost**. Threshold selected using validation AMS only; no refit on validation.

| Metric | Measured value |
|---|---:|
| accuracy | 0.677222 |
| precision | 0.972222 |
| recall | 0.056911 |
| f1 | 0.107527 |
| roc_auc | 0.894644 |
| pr_auc | 0.818934 |
| specificity | 0.999156 |
| ams | 0.619961 |
| threshold | 0.950776 |

Test confusion matrix (rows true b/s, columns predicted b/s): `[[1184, 1], [580, 35]]`.

The selected threshold is very strict: 35 of 615 test signal events passed, while 580 were missed. The much lower test AMS than validation AMS illustrates the instability of threshold optimization on a small weighted sample. A high ROC-AUC does not imply a useful chosen operating point. Keep these observed limitations alongside any portfolio performance claim; do not retune against this test set.

Classification metrics are unweighted. PR-AUC is trapezoidal area, not average precision. AMS uses physical Weight multiplied by full-release class count / evaluation-partition class count, natural logarithm and b_r=10. Small-sample AMS is a noisy extrapolation and cannot be presented as a discovery significance or challenge leaderboard score.

This is a development demonstration, not full-release training. Models were trained without physical sample weighting; weights were retained separately for AMS. Full-mode capability is implemented but has not been benchmarked here.

Raw timestamped JSON includes configuration, actual dependencies, split IDs, curves and the classification report under `reports/metrics/` (ignored by Git).

![Official-data visible mass](../assets/figures/visible_mass.png)

![Selected-model final test confusion matrix](../assets/figures/test_confusion_matrix.png)

## Validation recall trade-off review · 2026-12-08

The original XGBoost run's verified 1,800-event validation snapshot contains 615 signal and 1,185 background events. The following comparisons use only these saved scores; no test predictions, retraining or deployment changes were made.

| Operating point | Threshold | Signal recall | Precision | False positives | False-positive rate | Weighted AMS |
|---|---:|---:|---:|---:|---:|---:|
| Frozen saved threshold | 0.950776 | 7.15% | 97.78% | 1 | 0.08% | 3.292721 |
| Empirical recall ≥50% | 0.734227 | 50.08% | 82.80% | 64 | 5.40% | 3.032765 |
| Reference 0.5 | 0.500000 | 70.41% | 75.83% | 138 | 11.65% | 2.644023 |
| Empirical recall ≥80% | 0.345515 | 80.00% | 69.69% | 214 | 18.06% | 2.380323 |
| Empirical recall ≥90% | 0.167537 | 90.08% | 56.76% | 422 | 35.61% | 1.889620 |

Recall targets use the highest exact inclusive score cutoff meeting the target, with ties retained. Precision/recall/false-positive rate are unweighted; AMS retains the physical weight convention above. These comparisons describe a sensitivity/background trade-off, not an independently established improvement. Increasing recall here lowers AMS. No target is automatically recommended: choose an objective and acceptable background budget before freezing a future operating point, then assess it on genuinely independent data. Repeated validation exploration does not remove selection optimism or small-sample tail uncertainty. Exact diagnostics and snapshot digest are saved locally under ignored reports/research/threshold-recall-review.json.

## Tuned development candidate comparison · 2026-12-08

Four declared experiments used samples of 24,000/48,000 events and seeds 42/43. Every original validation/test EventId was excluded before sampling; each experiment then used the standard 70% training / 15% validation / 15% unscored test allocation. Thus 24,000/48,000 denote total sampled events, not fitting-row counts. Models within each run share identical partitions. Three-fold stratified training-only ROC-AUC search selected logistic C from 0.1/1/10 and tree maximum depth from 3/6. Final model selection within each run used validation ROC-AUC; thresholds used validation AMS. No final-test scoring or activation occurred.

Random forest used 200 trees and minimum leaf size 2. XGBoost used 300 trees, learning rate 0.05, row/column sampling 0.9 and L2 regularization 2; effective parameters and versions are retained in each local report. This bounded comparison was declared before submitting the four jobs, rather than extended after observing outcomes.

| Sample | Seed | Logistic validation AUC | Forest validation AUC | XGBoost validation AUC | Selected XGBoost recall | Selected XGBoost AMS |
|---:|---:|---:|---:|---:|---:|---:|
| 24,000 | 42 | 0.823136 | 0.882460 | 0.910518 | 38.21% | 4.262279 |
| 24,000 | 43 | 0.814821 | 0.882087 | 0.905867 | 15.93% | 6.266101 |
| 48,000 | 42 | 0.811155 | 0.868097 | 0.896813 | 36.91% | 3.763609 |
| 48,000 | 43 | 0.822817 | 0.886294 | 0.907696 | 41.91% | 3.536590 |

XGBoost leads the two alternatives within all four matched runs. The larger samples do not consistently have higher validation AUC; validation-optimized AMS/recall also varies substantially. These runs overlap and are not independent replicates or confidence bounds. Their holdouts differ from the original run and from one another, so the numbers do not establish an improvement over the active original model or reliable new-data performance. Any future candidate choice, threshold objective and external evaluation protocol must freeze before new independent labels are inspected.

The twelve model comparisons appear in Research Tools → Experiments; four selected XGBoost artifacts are registered as unpromoted candidates in Project Control → Model registry. The original model remains active. Local ignored records: reports/development/stronger-candidates-plan.json (declared plan, job IDs, complete results and integrity checks) and reports/research/stronger-candidates-comparison.csv. All original validation/test IDs were checked against every new partition, registered artifacts passed digest checks, and all six original protected artifact hashes plus the active pointer remained unchanged.
