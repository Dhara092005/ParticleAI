# Contributing to ParticleAI

ParticleAI is an independent educational project using official simulated ATLAS events. Contributions should preserve reproducibility, honest scientific reporting and private runtime data boundaries. Read [AGENTS.md](AGENTS.md), the [methodology](docs/METHODOLOGY.md) and the [README limitations](README.md#scientific-limitations) before changing scientific behavior.

## Set up a clean development environment

Fork the [repository](https://github.com/Dhara092005/ParticleAI) on GitHub, clone your fork and create a focused branch. Replace YOUR_USERNAME with your GitHub username:

```bash
git clone https://github.com/YOUR_USERNAME/ParticleAI.git
cd ParticleAI
git switch -c docs/describe-your-change
```

Use Python 3.12. On Windows PowerShell, activation is optional:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-lock.txt
.\.venv\Scripts\python -m scripts.setup
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m ruff format --check .
```

On macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m scripts.setup
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Routine tests use explicitly synthetic fixtures and run without datasets, saved models or local accounts. Do not copy private runtime files into a test to make it pass. For interactive scientific work, follow the separate [download and initial-training instructions](README.md#install-locally); those operations require network access, disk space and fitting time. A clean checkout has no pretrained artifacts.

On Windows, a deeply nested system temporary directory can cause file-not-found errors when generated filenames exceed path limits. If that occurs, rerun pytest with --basetemp pointing to a short, writable, dedicated test directory. Use a disposable directory: pytest manages and clears its contents.

## Choose and implement a focused change

- Search existing [issues](https://github.com/Dhara092005/ParticleAI/issues) before opening a bug or proposing a substantial feature. Explain the problem and expected behavior.
- Keep code changes narrow. Add a regression test when fixing meaningful behavior; documentation-only edits normally need link/content checks rather than new tests.
- Use the pinned dependencies. Explain any dependency change and keep requirements.txt and requirements-lock.txt consistent; verify a changed lock in a fresh Python 3.12 environment.
- Update the relevant documentation and [PROJECT_STATUS.md](PROJECT_STATUS.md) with checks actually performed and any remaining limits. Add an Unreleased entry to [CHANGELOG.md](CHANGELOG.md) for user-visible changes; preserve historical release notes.

## Preserve scientific safeguards

- Use the official [CERN record 328](https://opendata.cern.ch/record/328) and retain DOI/CC0 attribution. Never invent scientific events, measured results or external validation. Synthetic data belongs only in software tests and must be clearly labelled.
- Keep the exact 30 FEATURES from src/data_loader.py as estimator inputs. Exclude EventId, labels, physical weights and historical partition metadata. Respect missing-value and unit conventions.
- Split before fitting transforms. Fit preprocessing and cross-validation on training data only; select models and thresholds on validation data. Protect saved evaluation IDs and the original frozen test assessment from adaptive reuse.
- Preserve the physical-weight AMS convention, inverse class-inclusion correction, natural logarithm and background regularizer b_r=10. Distinguish count-based classification metrics from weighted yields.
- Describe SHAP as association and raw scores as uncalibrated. Report uncertainty assumptions, sample sizes, selection procedures and limitations alongside performance.
- Treat local Joblib files as executable trusted artifacts. Do not add uploaded-model loading. Do not activate candidates or consume an evaluation protocol merely to verify a documentation or UI change.

## Verify before opening a pull request

Run the three pytest/Ruff commands above from the project root using your environment's Python, then:

```bash
git diff --check
git status --short
git diff --stat
git diff --cached --stat
```

Inspect the actual diff, including staged files. GitHub Actions also checks lint/format, runs tests on Linux, builds the Docker image and runs tests inside it. Relevant local integration checks under scripts/verify_*.py may require genuine downloaded data, a trained model or configured state; read each script before running it and report exactly which checks you ran. Do not invoke --submit just for a routine source check: it can register candidates and queue research jobs.

For UI changes, inspect the affected views and include a screenshot without secrets, personal data or private paths. For scientific changes, explain leakage controls, provenance and how original frozen artifacts were protected. Do not claim that synthetic test success validates scientific performance.

## Keep private and generated files out of Git

Never commit datasets, model binaries, .venv, credentials, local accounts, uploaded evaluation data or runtime reports. Keep them in their ignored locations: data/, models/, .state/, .evaluation_data/ and reports/. Streamlit secrets belong in .streamlit/secrets.toml. Notebook outputs must be cleared before committing.

Ignore rules do not remove previously tracked files. Check git status and the staged diff before publishing. If a credential was exposed, revoke/rotate it promptly; a deletion commit alone does not remove it from history. Do not post passwords, tokens or private event tables in issues, logs or screenshots.

## Submit a reviewable pull request

Push the branch to your fork and open a pull request against main. Describe the concrete problem, resulting behavior, checks performed and any scientific or operational limits. Link the relevant issue and include screenshots for visible changes. Keep measurements and claims traceable to their source; source-only contributions should not include local scientific artifacts.

For bug reports, provide a minimal reproduction, expected/actual behavior, Python/OS versions and sanitized error output. If you suspect a security issue, avoid publishing exploit details or secrets in a public issue; use GitHub's private vulnerability reporting option if it is enabled. Otherwise ask the maintainer for a private contact route without disclosing sensitive details publicly.

Contributed software is covered by the repository's [MIT license](LICENSE); official ATLAS data retains its separate CC0 attribution requirements.
