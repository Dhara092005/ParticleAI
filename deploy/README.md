# Deployment boundaries

ParticleAI has separate local-research and public-portfolio entry points. Nothing in this directory is installed, enabled or published automatically.

## Free public portfolio hosting

Live app: [particleai-dhara.streamlit.app](https://particleai-dhara.streamlit.app/). Deployed with Python 3.12; scientific analysis and single-event prediction were verified in the live browser.

Use **deploy/community/streamlit_app.py** for Streamlit Community Cloud. Keep **app.py** for local/private research: it includes setup and administrative workflows that must not be exposed as an unauthenticated public service.

The public entry point contains only overview, scientific analysis, frozen model results, single-event prediction, bounded CSV prediction and attribution. It does not import the local login/control UI, configure accounts, launch jobs, train models, activate candidates or consume evaluation protocols. It loads a fixed previously trained model and a genuine 8,400-row original training sample; held-out rows are excluded from the interactive analysis sample. The original held-out report is displayed without recalculating it. This is a public portfolio, not certified production research infrastructure.

The model, sample and frozen metrics are distributed separately as **particleai-runtime.zip** on the **portfolio-runtime-v1** GitHub release. They are intentionally public deployment assets, not credentials or private runtime state. No model or dataset is committed to source Git. The source manifest assets/portfolio-runtime.json pins the complete ZIP SHA-256; a mismatched download fails before trusted Joblib deserialization. Runtime files are read in memory, without extracting paths from the ZIP. Never replace this source with uploaded serialized models or an untrusted release.

Owner preparation: `python -m scripts.build_portfolio_runtime` exports the selected trusted model, original training IDs and frozen metrics without fitting or evaluation. Its output is under ignored reports/portfolio/. Publish that exact owner-reviewed ZIP as a release asset, then update the source manifest URL/digest if creating a new runtime version. Publishing a different model requires a new reviewed artifact/version; do not overwrite immutable scientific records.

Deployment settings:

- Repository: **Dhara092005/ParticleAI**; branch: **main**.
- Main file: **deploy/community/streamlit_app.py**.
- Python: **3.12** in Advanced settings.
- Dependencies: the entry-point directory's requirements.txt includes the pinned root lock; packages.txt installs libgomp1.
- No secrets, administrator password, API token, external database or paid disk is required for this public surface.

Visitors may submit up to 5 MiB / 5,000 rows per CSV. Predictions use the saved pipeline/threshold and formula-neutralized CSV export. Uploaded content is processed in memory and is not intentionally persisted by the application; do not submit private or sensitive data. This limit is not a substitute for provider resource controls or abuse protection. Free hosting can sleep/restart and is subject to changing provider limits. Initial/wake-up loads download the small pinned release artifact; no live retraining or full CERN download is performed. GitHub/hosting outages show a safe load-error page instead of fabricated results.

Official hosting instructions: [Streamlit deploy guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). Hosting account sign-in and GitHub authorization are owner steps when required. Verify the resulting public URL, analysis and a non-sensitive official-example prediction before sharing it.

## Private full research deployment

Before sharing access, create the first administrator in **Project control → Access & audit**, then use named viewer/scientist/admin accounts. There is no default password. Password hashes use PBKDF2-HMAC-SHA256 with a random salt and 600,000 iterations. Five failed attempts lock a known account for ten minutes. Sessions expire after eight hours. Administrators can issue/revoke expiring API tokens (1–90 days); only token digests are retained. Once accounts exist, the API requires these tokens and does not accept the legacy shared environment bearer token. Health remains public. Keep at least one enabled administrator.

`.state/` contains the SQLite control database, account hashes, token digests, audit chain, model pointers, job status and evaluation reservations. It must remain private to the service owner. Back it up consistently together with models/reports/validation snapshots and source data. It is ignored by both Git and Docker build context; do not copy it into source archives. Local filesystem administrators remain trusted. Hash-linked audit records detect accidental edits, not a fully rewritten history by a privileged attacker. No claim of certified security, regulatory compliance or hostile multi-tenant isolation is made.

`nginx.conf.example` is an unexecuted TLS/rate-limit reverse-proxy template for the API, with deliberately invalid hostname/certificate placeholders. Supply actual certificates and review networking, origin controls, logging, secret storage, worker/resource isolation and backups before any deployment. The standard-library API binds to 127.0.0.1 and is not an internet production server. The template does not deploy or secure the Streamlit dashboard; keep that local or provide separately reviewed TLS/authenticated hosting. No TLS handshake or nginx installation was tested here. Public hosting requires explicit owner approval.

Start the local dashboard with `python -m streamlit run app.py --server.address 127.0.0.1`; start the local API with `python -m src.api --port 8000`. Restart older running services after upgrading source. The updated API resolves and verifies the active model on each model/prediction/readiness request, so subsequent reviewed registry activations take effect without replacing scientific artifacts. Its response includes the loaded run identity. Corrupt artifacts fail closed.

Background workers are launched on job submission with hidden windows on Windows. Use **Training jobs** to inspect, cancel or recover them. Do not terminate arbitrary PIDs or manually remove a live training lock. Cancellation is cooperative after the current fit/stage. A dead worker leaves interrupted history; queued jobs can be resumed by starting a worker, while interrupted work is not silently retried. The queue is single-worker and bounded to ten pending/running jobs; it is not a distributed resource scheduler.

External evaluation CSVs are private runtime inputs under `.evaluation_data/`, excluded from Git/Docker/source archives. Treat them according to their source permissions. Back up this directory with the matching control database; restoring an older database must not erase consumption history or turn used data back into a fresh holdout. External jobs need the original reference CSV for conservative overlap screening. A stopped process during scoring leaves a consumed assessment; do not reset it manually to retry performance selection. No external data or performance result is shipped as a demonstration fixture.
