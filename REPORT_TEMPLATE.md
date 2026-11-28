# Internship Assignment Report: Intelligent Candidate–Job Suitability Evaluator

## Abstract
This project builds a prototype NLP/ML system to compare resume text with a job description and present a matching score, suitability category, skill overlap, missing recognized skills, experience/qualification indicators, and an explanation. All training examples are synthetic and heuristically labelled; therefore, model performance is illustrative only and not hiring-validity evidence.

## Problem statement
Candidate profiles and job descriptions are unstructured text. The goal is to surface relevant evidence consistently while clearly separating detected information from unknown information.

## Dataset & provenance
The dataset is generated locally using `generate_dataset.py`: 1,200 synthetic records across five job families. No real candidate data is used. Ground-truth labels come from a simulated skill-overlap rule with small exceptions. This makes labels reproducible but inherently circular and simplistic. See generated dataset columns and README for details.

## EDA
After running `python train.py`, insert the generated plots and describe: (1) class balance overall, (2) class balance by role, (3) most common skill terms, (4) outliers/ambiguous cases, and (5) text length/coverage patterns. Because the dataset is artificial, findings should be described as properties of the generator, not the labour market.

## Preprocessing & feature engineering
Resume and job description are combined as text. TF-IDF with unigram/bigram features provides sparse textual features. A diagnostics component separately extracts a limited set of recognized skills, experience-year expressions and qualification terms. Unknown or missing terms are treated cautiously.

## Models & experiment setup
Compare Logistic Regression, Multinomial Naive Bayes and Random Forest. Use a stratified 75/25 holdout split with fixed random seed 42. Select model by F1 and report accuracy, precision, recall, F1 and ROC-AUC. This is a demonstration split; cross-validation and source/group-based splitting are recommended for real data.

## Results
Paste model_metrics.csv table and model_comparison.png here. Report selected model and metrics without implying real-world validity.


## Error analysis
Review at least five rows from `reports/error_cases.csv` and `reports/challenging_cases.csv`. For each, describe likely reason (skill phrase miss, overlap threshold, sparse text, ambiguous label, model boundary) and proposed fix. Use actual generated rows from the run; don't invent case outcomes.

## UI and API
The Streamlit UI accepts a PDF or text resume and job description, and displays the prediction outputs. The `predict(resume, job_description)` function returns a JSON-compatible dictionary.

## Reliability, fairness, privacy and limitations
The prototype is not suitable for hiring decisions. Synthetic labels, limited skill vocabulary, lack of calibration, limited validation, possible text artifacts, and untested fairness are important risks. Missing evidence is not confirmed mismatch. Do not use protected characteristics. Human review is essential.

## Conclusion & future work
Replace synthetic examples with consented and reviewed data, add skill ontology and synonym handling, conduct group-aware cross-validation, calibrate scores, assess fairness, and evaluate false-positive/false-negative cases with human reviewers before considering deployment.
