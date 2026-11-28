from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,classification_report
from matcher import BASE,build_models,load_training_data


def main():
    out=BASE/'outputs'; reports=BASE/'reports'; models_dir=BASE/'models'
    out.mkdir(exist_ok=True); reports.mkdir(exist_ok=True); models_dir.mkdir(exist_ok=True)
    df=load_training_data()
    X=df.combined_text; y=df.label
    X_train,X_test,y_train,y_test,idx_train,idx_test=train_test_split(X,y,df.index,test_size=.25,random_state=42,stratify=y)
    results=[]; trained={}
    for name,model in build_models().items():
        model.fit(X_train,y_train)
        pred=model.predict(X_test); proba=model.predict_proba(X_test)[:,1]
        metrics={'model':name,'accuracy':accuracy_score(y_test,pred),'precision':precision_score(y_test,pred,zero_division=0),'recall':recall_score(y_test,pred,zero_division=0),'f1':f1_score(y_test,pred,zero_division=0),'roc_auc':roc_auc_score(y_test,proba)}
        results.append(metrics); trained[name]={'model':model,'metrics':metrics}
    metric_df=pd.DataFrame(results).sort_values('f1',ascending=False)
    metric_df.to_csv(out/'model_metrics.csv',index=False)
    best_name=metric_df.iloc[0]['model']; best=trained[best_name]['model']
    joblib.dump({'model':best,'model_name':best_name,'metrics':trained[best_name]['metrics']},models_dir/'candidate_job_match.joblib')
    # Save test-set predictions for reproducible error analysis
    pred=best.predict(X_test); probs=best.predict_proba(X_test)[:,1]
    test_df=df.loc[idx_test].copy(); test_df['predicted_label']=pred; test_df['predicted_probability']=probs; test_df['correct']=test_df.label==pred
    test_df.to_csv(out/'test_predictions.csv',index=False)
    errors=test_df[test_df.correct==False].head(10)
    errors[['job_category','resume_text','job_description','label','predicted_label','predicted_probability']].to_csv(reports/'error_cases.csv',index=False)
    # charts
    plt.figure(figsize=(8,5)); metric_df.set_index('model')[['accuracy','precision','recall','f1','roc_auc']].plot(kind='bar',figsize=(10,5)); plt.ylim(0,1); plt.ylabel('Score'); plt.title('Model comparison on held-out synthetic test set'); plt.tight_layout(); plt.savefig(out/'model_comparison.png',dpi=150); plt.close()
    counts=df.groupby('job_category').label.agg(['count','mean']).rename(columns={'count':'rows','mean':'positive_rate'}); counts.to_csv(out/'category_distribution.csv')
    plt.figure(figsize=(8,5)); counts['positive_rate'].plot(kind='bar'); plt.ylabel('Positive-label proportion'); plt.title('Synthetic label rate by job category'); plt.ylim(0,1); plt.tight_layout(); plt.savefig(out/'category_positive_rate.png',dpi=150); plt.close()
    plt.figure(figsize=(6,5)); cm=confusion_matrix(y_test,pred); plt.imshow(cm); plt.title('Confusion matrix - selected model'); plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.xticks([0,1],['Unsuitable','Suitable']); plt.yticks([0,1],['Unsuitable','Suitable']);
    for (i,j),v in np.ndenumerate(cm): plt.text(j,i,str(v),ha='center',va='center')
    plt.tight_layout(); plt.savefig(out/'confusion_matrix.png',dpi=150); plt.close()
    # At least five case-level errors/challenges, include uncertain/low-confidence cases as well.
    hard=test_df.sort_values('predicted_probability',key=lambda s:abs(s-.5)).head(10)
    hard[['job_category','resume_text','job_description','label','predicted_label','predicted_probability','correct']].to_csv(reports/'challenging_cases.csv',index=False)
    report={'dataset_rows':len(df),'train_rows':len(X_train),'test_rows':len(X_test),'label_counts':df.label.value_counts().to_dict(),'models':results,'selected_model':best_name,'selected_test_report':classification_report(y_test,pred,output_dict=True),'category_summary':counts.to_dict()}
    with open(reports/'training_summary.json','w') as f: json.dump(report,f,indent=2)
    print(metric_df.to_string(index=False)); print(f'Best by F1: {best_name}; artifacts saved in outputs/ and reports/')
if __name__=='__main__': main()
