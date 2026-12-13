# Deployment boundaries

ParticleAI runs the same app.py dashboard locally and on the public host. The Community Cloud launcher restores scientific runtime files and applies public viewer permissions; it does not replace the interface.

## Free public portfolio hosting

Live app: [particleai-dhara.streamlit.app](https://particleai-dhara.streamlit.app/). The original eleven-view dashboard is served through **deploy/community/streamlit_app.py**, which executes the repository's **app.py** with the same theme, navigation, hero, scientific charts and prediction forms.

The launcher sets PARTICLEAI_PUBLIC_READONLY=1. Public visitors always receive viewer permissions; they cannot acquire local-owner setup privileges even if no accounts exist. Training, background studies, model activation, evaluation consumption and account creation remain disabled. Local execution of app.py retains existing owner/account behavior. No credentials or private control database are copied to the host. A fresh serving registry adopts the existing saved model; it does not fit, evaluate or select a new one. Free ephemeral hosting is not intended for durable owner research jobs.

The original model, exact frozen report, saved validation snapshot and full official ATLAS CSV are published separately as **particleai-dashboard-runtime.zip** on **dashboard-runtime-v1**. The source manifest **assets/dashboard-runtime.json** pins archive and individual file sizes/hashes. Download is streamed; the whole archive and every allow-listed member are verified before files are restored. Path traversal, extra members, oversized files and mismatched digests fail closed. No arbitrary uploaded Joblib model is accepted. Dataset/model/report binaries remain outside Git source; the release intentionally contains only public scientific deployment inputs. Official data: CC0, DOI 10.7483/OPENDATA.ATLAS.ZBP2.M5T8.

Owner preparation: `python -m scripts.build_dashboard_runtime` packages existing trusted inputs under ignored reports/portfolio/. Publish that exact owner-reviewed ZIP, then update the manifest URL/digest for a new immutable runtime version. No training, threshold search or new final-test prediction is performed by export or startup. The former six-view src/portfolio_ui.py and portfolio-runtime-v1 are retained for compatibility; they are no longer the deployed entry point.

Deployment settings:

- Repository: **Dhara092005/ParticleAI**; branch: **main**.
- Main file: **deploy/community/streamlit_app.py**, executing the original **app.py**.
- Python: **3.12** in Advanced settings.
- Dependencies: the entry-point directory's requirements.txt includes the pinned root lock; packages.txt installs libgomp1.
- No secrets, administrator password, API token, external database or paid disk is required for public viewer access.

Hosted exploration selects the same stratified row positions as the local loader using the label vector first, then streams just those feature rows from the pinned full-release CSV. Population counts, seed, selected event IDs and order match the local preview. It bounds memory rather than loading all feature copies for each EDA sample; these display samples do not alter original experiment partitions or metrics. Exact training/validation context and SHAP still use the saved event identifiers. The initial local CSV is identical to the owner-published official file; public file-presence checks do not certify new data provenance or independent evaluation.

Public CSV predictions are capped at 5 MiB/5,000 rows; local limits remain 25 MB/100,000 rows. Uploads are processed in memory and are not intentionally saved by the app; do not upload private/sensitive data. Free hosting may sleep/restart and remains subject to resource limits. Startup downloads the pinned scientific runtime without live retraining. Existing frozen test results remain fixed; validation diagnostics are not new independent claims.

Official instructions: [Streamlit deploy guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). Hosting account sign-in and GitHub authorization are owner steps when required. Verify the resulting URL, original dashboard layout, scientific analysis and an official-example prediction before sharing it.

## Automated live checks

The **ParticleAI live regression** workflow runs after successful ParticleAI CI on trusted main-branch pushes, or manually through Actions. It uses a fresh anonymous Chromium context, waits up to eight minutes for the exact expected build marker and verifies the original layout/eleven views, an analysis chart, prediction/SHAP for the official example, invalid CSV feedback/issue export, disabled public training and service diagnostics. The invalid CSV is an explicitly synthetic software test fixture and is never scored. No credentials, real user uploads or browser storage are used or archived.

The check is scripts/check_live_deployment.py. Its separate environment installs pinned Playwright 1.66.0 and greenlet 3.5.6 from deploy/checks/requirements.txt; normal app requirements stay unchanged. Chromium and OS dependencies are installed only on the GitHub runner. See [Playwright CI instructions](https://playwright.dev/python/docs/ci). Failed runs retain one screenshot containing only public/test UI for seven days; they do not save browser traces, cookies or uploaded user data. The workflow token has contents-read permission only, and pull-request workflows cannot trigger this deployment check.

The script skips an expected revision when a newer main commit supersedes it and makes no live-verification claim for that old revision. Free-host sleep, service/network outages and deploy delays can cause failures; inspect the job result before assuming a scientific-model problem. This workflow checks behavior after updates, not continuous uptime or guaranteed resource availability. Local visual checks use the supported browser tools; the CI browser script is not run against the user's desktop browser.

## Private full research deployment

Before sharing access, create the first administrator in **Project control → Access & audit**, then use named viewer/scientist/admin accounts. There is no default password. Password hashes use PBKDF2-HMAC-SHA256 with a random salt and 600,000 iterations. Five failed attempts lock a known account for ten minutes. Sessions expire after eight hours. Administrators can issue/revoke expiring API tokens (1–90 days); only token digests are retained. Once accounts exist, the API requires these tokens and does not accept the legacy shared environment bearer token. Health remains public. Keep at least one enabled administrator.

`.state/` contains the SQLite control database, account hashes, token digests, audit chain, model pointers, job status and evaluation reservations. It must remain private to the service owner. Back it up consistently together with models/reports/validation snapshots and source data. It is ignored by both Git and Docker build context; do not copy it into source archives. Local filesystem administrators remain trusted. Hash-linked audit records detect accidental edits, not a fully rewritten history by a privileged attacker. No claim of certified security, regulatory compliance or hostile multi-tenant isolation is made.

`nginx.conf.example` is an unexecuted TLS/rate-limit reverse-proxy template for the API, with deliberately invalid hostname/certificate placeholders. Supply actual certificates and review networking, origin controls, logging, secret storage, worker/resource isolation and backups before any deployment. The standard-library API binds to 127.0.0.1 and is not an internet production server. The template does not deploy or secure the Streamlit dashboard; keep that local or provide separately reviewed TLS/authenticated hosting. No TLS handshake or nginx installation was tested here. Public hosting requires explicit owner approval.

Start the local dashboard with `python -m streamlit run app.py --server.address 127.0.0.1`; start the local API with `python -m src.api --port 8000`. Restart older running services after upgrading source. The updated API resolves and verifies the active model on each model/prediction/readiness request, so subsequent reviewed registry activations take effect without replacing scientific artifacts. Its response includes the loaded run identity. Corrupt artifacts fail closed.

Background workers are launched on job submission with hidden windows on Windows. Use **Training jobs** to inspect, cancel or recover them. Do not terminate arbitrary PIDs or manually remove a live training lock. Cancellation is cooperative after the current fit/stage. A dead worker leaves interrupted history; queued jobs can be resumed by starting a worker, while interrupted work is not silently retried. The queue is single-worker and bounded to ten pending/running jobs; it is not a distributed resource scheduler.

External evaluation CSVs are private runtime inputs under `.evaluation_data/`, excluded from Git/Docker/source archives. Treat them according to their source permissions. Back up this directory with the matching control database; restoring an older database must not erase consumption history or turn used data back into a fresh holdout. External jobs need the original reference CSV for conservative overlap screening. A stopped process during scoring leaves a consumed assessment; do not reset it manually to retry performance selection. No external data or performance result is shipped as a demonstration fixture.
