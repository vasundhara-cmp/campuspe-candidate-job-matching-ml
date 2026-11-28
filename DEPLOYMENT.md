# Live demo deployment (Streamlit Community Cloud)

A public live URL cannot be created from this workspace alone because it requires the owner's GitHub account and authorization to deploy. Do not submit a made-up URL. Follow these steps to obtain the real link:


1. Extract the project ZIP.
2. Create a GitHub repository (public is easiest for Streamlit Community Cloud) named `candidate-job-match-ai`.
3. Upload the **contents** of the `candidate_job_match_project` folder to the repository root (ensure `app.py`, `matcher.py`, `requirements.txt`, `models/`, `data/` are at root).
4. Visit https://share.streamlit.io/ and sign in with GitHub.
5. Click **Create app** / **Deploy an app**; select your repository, branch `main`, and main file path `app.py`.
6. In advanced settings, choose Python 3.11 if available, then deploy.
7. Wait for the build to finish. Open the app and test a sample resume and job description.
8. Copy the generated URL (usually `https://<app-name>.streamlit.app`) and paste that exact URL into the assignment's “Live Demo / Application Link (if deployed)” field.

If the app fails to build, check Streamlit logs. Verify dependencies, repository root placement, and that the tracked model file exists at `models/candidate_job_match.joblib`.


## Local smoke test

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Deployment reference: https://docs.streamlit.io/deploy/streamlit-community-cloud
