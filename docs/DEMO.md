# ParticleAI demo walkthrough

Repository: [Dhara092005/ParticleAI](https://github.com/Dhara092005/ParticleAI).

This is a recording guide for a 2–3 minute demonstration, not a published video. Record the actual local application using your screen recorder; no live public deployment is implied.

## Prepare the demonstration

1. Follow the README installation, official-data download and initial training commands. A source checkout contains no dataset, pretrained model, saved results or private registry.
2. Start the dashboard with `python -m streamlit run app.py` and open localhost:8501. Check that the selected model and saved results are available.
3. Prepare a CSV with all 30 canonical features using genuine downloaded events. The recorded local verification used eight original training events. Do not invent scientific measurements or present a test event as new independent evaluation data. Keep uploads and predictions outside Git.
4. Precompute SHAP on a small event count if needed, then rehearse the controls. Avoid showing account credentials, tokens, private audit contents or external-upload details in the recording.

## Timed script

| Time | Show | Explain |
|---|---|---|
| 0:00–0:20 | Overview and workflow | “ParticleAI is an independent educational project using simulated CERN ATLAS open data to classify Higgs signal and background.” |
| 0:20–0:45 | Data explorer and Scientific analysis | Show the 30 input features, class distribution and one measured distribution. Explain that metadata and physical weights are excluded from model inputs; missing values are handled inside training-only pipelines. |
| 0:45–1:15 | Model performance and Threshold analysis | Identify the run and its actual frozen metrics. Move a validation recall preview and show false positives increasing. Explain that validation previews do not replace the original test results or deploy a new threshold. |
| 1:15–1:45 | Single event | Classify a genuine example and show its SHAP waterfall. Describe the score as a model output and the explanation as statistical association, not a physical cause or discovery. |
| 1:45–2:10 | Batch prediction | Upload the prepared scientific CSV, classify it and download predictions. Show that the results remain visible after download. |
| 2:10–2:40 | Research tools, then About | Briefly show saved experiment comparisons or the model registry if present locally. Finish with the GitHub link and limitations. Do not activate a candidate or consume an evaluation merely to demonstrate a control. |

Use the values actually displayed in your run. The previously recorded original model had test ROC-AUC 0.894644 and recall 0.056911 at threshold 0.950776; another run may differ. Present both ranking performance and the strict threshold's missed signals. New candidates were compared on their own validation partitions and have not received a genuine independent external assessment.

## Suggested closing narration

“The project combines reproducible data handling, model comparison and explainable inference. It is an educational simulation study, not a detector analysis or discovery claim. The code and setup instructions are on GitHub. Future scientific work requires independently sourced labelled data and physically supported systematic variations.”

After recording, review the entire video for private information and accurate narration before adding its URL to the README or a portfolio. No demo-video URL is supplied until a real recording is published.
