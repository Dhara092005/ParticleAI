# Architecture

```mermaid
flowchart LR
  CERN[CERN record 328] --> D[Download + checksum + validation]
  D --> R[Ignored raw CSV]
  R --> S[Stratified sampling and 70/15/15 split]
  S --> T[Train-only preprocessing + optional CV]
  T --> M[Five model families]
  M --> V[Validation AUC selection + AMS threshold]
  V --> E[Selected-model final test]
  E --> A[Joblib + JSON run artifacts]
  A --> UI[Nine-view Streamlit dashboard]
  UI --> X[SHAP + permutation importance]
  UI --> P[Validated event and CSV inference]
```

`src/data_loader.py` owns provenance, downloads and schemas. `preprocessing.py` owns splitting and learned transformations. `train.py` orchestrates experiments; `evaluate.py` owns the numerical metrics. `predict.py` is shared by single/batch inference; `explainability.py` wraps the full pipeline. `exploration.py` and `visualization.py` supply scientific summaries/charts. `utils.py` centralizes paths, configuration, atomic JSON replacement and the exclusive training lock.

`app.py` provides eleven named views through a sidebar. A single router keeps UI state and error handling consistent. The app caches read-only sampled data, checks file modification time and clears the cache after download. UI fitting runs in a hidden local queue worker under a cross-process training lock. It is a local research application with optional named accounts, not a distributed multi-tenant service. Public hosting still requires reviewed TLS/networking, resource isolation, secret management and operational controls.

Batch uploads stay in memory, have byte/row limits, reject duplicate column headers and validate required numerical columns. Extra metadata is never passed to the estimator; exported string fields are neutralized for spreadsheet formula injection. No uploaded executable/model files are accepted. Prediction output retains extra columns for traceability. Avoid exposing the local research app to the public internet without additional controls.

Persistent artifacts and runtime directories are excluded from Git/Docker build context. Docker Compose mounts local data, models and reports and binds the service to localhost. CI tests with clearly synthetic fixtures, then verifies a Docker build on hosted Linux.

## Research extensions

`research_context` reconstructs exact saved train/validation rows, checks disjoint partitions and verifies source/model score reproduction against the SHA-256-checked validation snapshot. `calibration`, `quality` and `robustness` implement numerical diagnostics; `research_ui` exposes six focused tabs. Session signatures invalidate stale run/snapshot/model/source results. Uncertainty diagnostics remain in the threshold explorer.

`experiments` orchestrates unpromoted development batches with protected original validation/test IDs and a persisted progress manifest. The training engine has an explicit development-only mode that never scores a test holdout and never replaces current model/report pointers. Run comparison reads report metadata/validation metrics only. Runtime research/development artifacts are ignored.

`research_report` produces an escaped, standalone offline HTML with configuration, tables, available diagnostic charts, provenance and caveats, without event feature tables or split IDs. `api` serves bounded loopback JSON requests through the same prediction validation path. Health/readiness/schema/model/prediction routes separate liveness from readiness; optional environment bearer authentication excludes only liveness. No user-supplied artifact path, model upload, remote fitting endpoint or input logging is exposed. The standard-library local server is not a production hosting stack. CI additionally runs tests inside its built image; no external workflow execution or public deployment has been requested.

## Transactional project control

`control_store` uses SQLite transactions for model records, active/previous pointers, job queue/worker lease, protocols, accounts/token digests and audit history. Administrative audit entries chain SHA-256 digests; this detects edits but does not prevent a privileged filesystem owner from rewriting history. `.state/` is private runtime state and excluded from both Git and Docker build contexts.

`registry` validates trusted per-run artifacts and verified validation snapshots before registration. Reviews and activations record rationale and digests. Pointer swaps and audit events commit together; immutable source model/report files are not copied over. Default inference/report loading verifies active digests. The API resolves live model identity per request; developmental activations display validation-only metrics rather than inventing a final assessment. Explainability reconstructs exact saved IDs, including development runs with protected-pool exclusions.

`jobs` launches one hidden local worker with a transactional lease and heartbeat, bounded pending queue and owner/admin cancellation. A fit finishes before cooperative cancellation is observed; no arbitrary process is killed. Recovery checks worker PID liveness, marks interrupted jobs, and removes only a proven-dead training lock. `protocols` reserves label-blind IDs outside all recorded histories, binds model/source digests and consumes once before scoring. All training paths consult reservations while holding the training lock. `stability` performs repeated fitting bootstrap with disjoint inner/outer source events; `systematics` accepts only documented exact-ID paired supplied variations.

`security` implements salted PBKDF2-HMAC-SHA256 hashes, local roles, throttled login, eight-hour session expiry and digest-stored expiring tokens. Optional account setup has no default password. Once accounts exist, scoped account tokens replace legacy environment-token access. The API audits route/status/account without request features or credentials. Public TLS/rate-limit configuration remains an unexecuted template, not an installed service.

`external_evaluation` adds a separate external-assessment state machine in the control database: frozen → staged → checking → ready → running_consumed → complete/failed_consumed. Admission rejection permits corrected input without changing the frozen protocol; consumed assessments cannot be retried. Private CSVs live under ignored `.evaluation_data/`. Canonical feature fingerprints screen against the entire original reference and admitted/consumed external assessments without relying on globally unique EventIds. Model/data/reference digests and administrator-scoped queue permissions bind scoring. The UI lives inside Evaluation protocol and offers JSON/offline HTML results without exposing raw feature tables, IDs or fingerprint lists. External screening and scoring use the durable worker; screening computes no model outcomes. No external data is added to training paths and no scientific weights are invented.

External protocol version 2 additionally binds a validation-derived threshold selection: saved AMS or exact empirical recall ≥50%/80%/90%, candidate/model/report identity, snapshot digest and observed validation metrics. Candidate review is read-only and exports explicitly unfrozen drafts. The resolver uses verified saved validation scores only, never incoming external labels. Scoring reconstructs the frozen selection before model inference and uses its threshold for classification and conditional bootstrap, without editing the model bundle or deployment pointer. Selection/snapshot changes fail the consumed assessment. Version 1 retains its original model-bundle threshold rule. The primary external acceptance criterion remains ROC-AUC; recall targets govern operating-point selection only.
