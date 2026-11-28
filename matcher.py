"""Candidate-job suitability ML pipeline and callable predict(resume, job_description)."""
from __future__ import annotations
import re, json
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

BASE=Path(__file__).resolve().parent
MODEL_PATH=BASE/'models'/'candidate_job_match.joblib'
SKILL_LIST=['Python','SQL','Excel','Power BI','Statistics','Data Visualization','Machine Learning','Pandas','Scikit-learn','HTML','CSS','JavaScript','React','Git','Responsive Design','APIs','Docker','REST','Linux','AWS','Kubernetes','Networking','CI/CD','Communication','Problem Solving','Teamwork','Agile','Documentation','Leadership','Research','Presentation']


def combine_text(resume, job_description):
    return f"RESUME: {resume or ''} JOB DESCRIPTION: {job_description or ''}"


def extract_skills(text):
    low=(text or '').lower()
    return [s for s in SKILL_LIST if re.search(r'(?<![a-z0-9])'+re.escape(s.lower())+r'(?![a-z0-9])',low)]


def parse_years(text):
    matches=re.findall(r'(\d+(?:\.\d+)?)\s*(?:\+?\s*)?(?:years?|yrs?)\b',text or '',re.I)
    return max((float(x) for x in matches),default=None)


def match_diagnostics(resume, job_description):
    rskills=extract_skills(resume)
    jskills=extract_skills(job_description)
    matched=sorted(set(rskills)&set(jskills))
    missing=sorted(set(jskills)-set(rskills))
    ratio=len(matched)/len(jskills) if jskills else None
    exp=parse_years(resume)
    job_exp=parse_years(job_description)
    degree_terms=['b.tech','bachelor','b.sc','m.sc','master','degree','diploma','mba']
    resume_degree=any(x in (resume or '').lower() for x in degree_terms)
    job_degree=any(x in (job_description or '').lower() for x in degree_terms)
    return {'matched_skills':matched,'missing_skills':missing,'skill_overlap_ratio':ratio,
            'resume_experience_years':exp,'job_experience_requirement_years':job_exp,
            'qualification_found':bool(resume_degree),'qualification_requirement_detected':bool(job_degree)}


def _load_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError('Model is not trained yet. Run: python train.py')
    return joblib.load(MODEL_PATH)



def predict(resume, job_description):
    """Return JSON-serializable match estimate with transparent evidence and cautions."""
    bundle=_load_bundle()
    model=bundle['model']
    diagnostics=match_diagnostics(resume,job_description)
    raw_text=combine_text(resume,job_description)
    prob=float(model.predict_proba([raw_text])[0][1])
    score=round(prob*100)
    label='Suitable' if prob>=0.68 else ('Partially Suitable' if prob>=0.38 else 'Unsuitable')
    exp=diagnostics['resume_experience_years']; req=diagnostics['job_experience_requirement_years']
    exp_assessment='Experience not clearly stated' if exp is None else (f'{exp:g} years stated; requirement not detected' if req is None else ('Meets stated experience requirement' if exp>=req else f'{exp:g} years stated; below detected {req:g}-year requirement'))
    qual_assessment='Qualification information found' if diagnostics['qualification_found'] else 'Qualification not clearly stated; not treated as a confirmed mismatch'
    explanation=[]
    if diagnostics['skill_overlap_ratio'] is not None:
        explanation.append(f"Recognized skills overlap: {diagnostics['skill_overlap_ratio']:.0%} of job-description skills")
    explanation.append(f"Model confidence for positive class: {prob:.2f} (synthetic-training probability, not hiring probability)")
    if diagnostics['missing_skills']: explanation.append('Missing recognized skills: '+', '.join(diagnostics['missing_skills']))
    caveats=['This model was trained on synthetic, rule-labelled examples; it is a prototype, not a validated hiring tool.',
             'Unknown or differently worded skills may not be detected. Missing information is not proof of lack of ability.',
             'Do not use this score as the sole basis for hiring decisions. Review the resume manually.']
    return {'matching_score':score,'suitability':label,'matched_skills':diagnostics['matched_skills'],
            'missing_mandatory_requirements':diagnostics['missing_skills'],'experience_assessment':exp_assessment,
            'qualification_assessment':qual_assessment,'prediction_explanation':explanation,
            'recognized_skill_overlap':diagnostics['skill_overlap_ratio'],'model_probability':round(prob,4),
            'model_name':bundle['model_name'],'caveats':caveats}


def build_models():
    return {
      'Logistic Regression':Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True)),('clf',LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42))]),
      'Multinomial Naive Bayes':Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=1)),('clf',MultinomialNB(alpha=0.5))]),
      'Random Forest':Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=3000)),('clf',RandomForestClassifier(n_estimators=200,class_weight='balanced',min_samples_leaf=2,random_state=42,n_jobs=-1))])
    }


def load_training_data():
    import pandas as pd
    path=BASE/'data'/'synthetic_candidate_job_pairs.csv'
    if not path.exists():
        from generate_dataset import main
        main()
    df=pd.read_csv(path)
    df['combined_text']=df.apply(lambda r:combine_text(r.resume_text,r.job_description),axis=1)
    return df
