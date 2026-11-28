# Critical Thinking — Assignment Answers

These answers refer to the current prototype. Since its labels are synthetic and rule-generated, reported metrics demonstrate pipeline behavior only, not hiring validity.

## 1. How would you verify whether a model reporting 98% accuracy is reliable?
- Confirm the evaluation data is independent of training/validation and remove duplicate or near-duplicate candidate/job pairs.
- Inspect the class distribution; compare accuracy with majority-class baseline and report precision, recall, F1, ROC-AUC and PR-AUC.
- Use stratified cross-validation and candidate/source/group split where applicable to prevent leakage.
- Test on a separately collected, human-reviewed, representative benchmark and inspect calibration and confidence intervals.
- Test subgroup and job-category metrics, input-shift scenarios and edge cases. High accuracy alone is not enough.

## 2. How would you identify the root cause of incorrect predictions?
Review false positives and false negatives separately; inspect resume/JD text, extracted skills, feature values, model probability, preprocessing, label quality, and similar examples. Categorize causes (synonyms/unknown skill, ambiguous requirement, missing resume evidence, label inconsistency, category leakage, formatting/PDF extraction). Record the root-cause counts and prioritize frequent or high-impact causes. For this prototype, inspect `reports/error_cases.csv` and `reports/challenging_cases.csv`.

## 3. How would you improve performance without collecting additional data?
- Improve text normalization, phrase extraction and synonym handling using a documented skill ontology.
- Tune model parameters and thresholds using validation data only; calibrate probabilities.
- Remove leakage/artifact features, use robust cross-validation, and add class-appropriate metrics.
- Perform targeted error analysis and augment training examples only with transparent, carefully validated transformations (not synthetic duplicates in the test set).
- Add abstention/uncertainty behavior and human review for borderline cases.

## 4. How would your solution handle unseen skills, job roles and candidate profiles?
The current prototype flags a limited skill vocabulary and may miss novel terms. A stronger version would use an ontology such as ESCO/O*NET to map aliases, preserve unknown terms for review, and use text similarity with a fallback for out-of-vocabulary phrases. For unfamiliar job categories, avoid confidently extrapolating; provide a low-confidence/needs-review state and test with held-out categories. Do not label missing resume evidence as confirmed absence.

## 5. How would you monitor model performance and detect degradation after deployment?
Log versioned, privacy-minimized inputs/features, scores, confidence, reviewer feedback and outcome labels only with consent and retention controls. Monitor input drift (vocabulary, lengths, role distribution), score distribution, missing-data rates, latency, calibration, precision/recall/F1 when delayed labels arrive, and subgroup/category metrics. Set alert thresholds and review monthly or when drift/metrics breach thresholds; retrain only after validation and approval. Keep rollback/versioning.

## 6. Three significant limitations and measurable improvements
1. **Synthetic heuristic labels:** current evaluation is not real-world validity. Improvement: collect consented human-labelled pairs, double-label a sample, measure inter-annotator agreement, and test on a blind set.
2. **Limited vocabulary and simple skill extraction:** aliases and contextual meaning are missed. Improvement: expand ontology/alias coverage, measure skill extraction precision/recall on an annotated sample, and add unknown-skill reporting.
3. **Single random holdout and possible template leakage:** repeated templates may make metrics optimistic. Improvement: grouped split by template/source or role, repeated stratified/group CV, then an external test set; report mean, standard deviation, confidence intervals and category metrics.

## Score interpretation
The 0–100 score is the selected model's positive-class output probability scaled to a percentage. It is not a calibrated probability of hiring, performance, or success. Suitability thresholds are prototype thresholds. A missing skill is reported as not detected, not as proof the candidate lacks it.
