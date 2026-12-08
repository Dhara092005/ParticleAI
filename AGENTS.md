# ParticleAI development rules

- Use Python 3.12 and pinned dependencies. Run ruff check, ruff format --check and pytest.
- Never fabricate scientific events or performance. Synthetic fixtures belong only in tests.
- Source data: https://opendata.cern.ch/record/328; preserve DOI/CC0 attribution.
- Inputs are exactly the 30 FEATURES in src/data_loader.py. Exclude all metadata and weights.
- Split before fitting transforms. Train-only CV; validation-only selection and threshold search.
- Test results are for the selected model only. Avoid repeated adaptive use of the test set.
- AMS uses physical Weight, inverse class inclusion correction, natural log and b_r=10.
- SHAP describes statistical associations, not physical causes.
- Update PROJECT_STATUS.md with actual verification and limitations.
- Do not commit raw data, models, environments, credentials or runtime report JSON.
- Do not publish, push or deploy without explicit user approval.
- Local Joblib artifacts are trusted code. Never accept uploaded model files.
- Training lock recovery: verify its PID is no longer active before removing models/.training.lock.
