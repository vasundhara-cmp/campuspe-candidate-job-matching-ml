"""Generate transparent synthetic candidate-job pairs for demo/testing only."""
import random, json
from pathlib import Path
import pandas as pd

SEED=42
random.seed(SEED)
JOBS={
 'Data Analyst': ['SQL','Excel','Power BI','Python','Statistics','Data Visualization'],
 'Data Scientist': ['Python','Machine Learning','Statistics','Pandas','Scikit-learn','SQL'],
 'Frontend Developer': ['HTML','CSS','JavaScript','React','Git','Responsive Design'],
 'Backend Developer': ['Python','APIs','SQL','Git','Docker','REST'],
 'Cloud Engineer': ['Linux','AWS','Docker','Kubernetes','Networking','CI/CD'],
}
EXTRA=['Communication','Problem Solving','Teamwork','Agile','Documentation','Leadership','Research','Presentation']
DEGREES=['B.Tech Computer Science','B.Sc Computer Science','M.Sc Data Science','Bachelor of Information Technology','Diploma in Computer Engineering','MBA','Unspecified']
LEVELS=['Internship','Entry-level','Junior','Mid-level']

def build_pair(job, skills, rng):
    required=JOBS[job]
    # A controlled synthetic profile: each row has variable overlap and occasional misleading keyword stuffing.
    n_match=rng.randint(0,len(required))
    matched=set(rng.sample(required,n_match))
    missing=[s for s in required if s not in matched]
    add_skills=rng.sample([s for s in required+EXTRA if s not in matched],rng.randint(0,3))
    candidate_skills=list(matched)+add_skills
    rng.shuffle(candidate_skills)
    exp=rng.choice([0,0,0,1,2,3,4,5,7])
    degree=rng.choice(DEGREES)
    resume=f"Candidate profile. Skills: {', '.join(candidate_skills)}. Education: {degree}. Experience: {exp} years. Projects: {rng.choice(['dashboard project','web application','data pipeline','cloud deployment','academic research','internship project'])}."
    # Job text contains role-specific requirements, but is slightly varied.
    job_desc=f"We are hiring a {job}. Required skills: {', '.join(required)}. Preferred: {rng.choice(EXTRA)}. Minimum experience: {rng.choice([0,0,1,2])} years. Qualification: bachelor's degree or relevant equivalent."
    # Synthetic target is a documented heuristic, not human-annotated truth.
    overlap=len(matched)/len(required)
    label=int(overlap>=0.65 and exp>=0)
    # Make labels somewhat nuanced: experience and qualification influence some borderline cases.
    if overlap>=0.5 and exp>=2 and degree not in ['Unspecified','Diploma in Computer Engineering'] and rng.random()<0.35: label=1
    if overlap<0.35 and rng.random()<0.03: label=1
    return {'resume_text':resume,'job_description':job_desc,'job_category':job,'years_experience':exp,'qualification':degree,'skills_in_resume':', '.join(candidate_skills),'required_skills':', '.join(required),'label':label}

def main():
    rng=random.Random(SEED)
    rows=[]
    for job, skills in JOBS.items():
        for _ in range(240): rows.append(build_pair(job,skills,rng))
    df=pd.DataFrame(rows)
    out=Path(__file__).parent/'data'/'synthetic_candidate_job_pairs.csv'
    df.to_csv(out,index=False)
    print(f"Saved {len(df)} synthetic records to {out}")
if __name__=='__main__': main()
