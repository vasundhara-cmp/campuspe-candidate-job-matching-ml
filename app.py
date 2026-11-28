import streamlit as st
from matcher import predict, match_diagnostics
st.set_page_config(page_title='Candidate–Job Match AI',page_icon='🧩',layout='wide')
st.title('Candidate–Job Suitability Evaluator')
st.caption('Prototype ML tool • Resume + Job Description • Human review required')
with st.sidebar:
 st.header('About this prototype')
 st.write('Uses a trained NLP classifier plus transparent skill/experience diagnostics. Training data is synthetic; results are not validated for real hiring.')
 st.warning('Do not use this prototype as the sole basis for hiring decisions.')
resume_tab, job_tab = st.columns(2)
with resume_tab:
 st.subheader('Candidate resume')
 uploaded=st.file_uploader('Upload resume PDF (optional)',type=['pdf'])
 resume_text=st.text_area('Or paste resume text',height=250,placeholder='Paste resume details here...')
 if uploaded:
  try:
   from pypdf import PdfReader
   resume_text='\n'.join(p.extract_text() or '' for p in PdfReader(uploaded).pages)
   st.info('PDF text extracted. You can also edit the text in the box below.')
   resume_text=st.text_area('Extracted resume text',value=resume_text,height=250,key='pdf_text')
  except Exception as e: st.error(f'PDF extraction failed: {e}')
with job_tab:
 st.subheader('Job description')
 job_description=st.text_area('Paste job description',height=340,placeholder='Role title, responsibilities, required skills, qualification, experience...')
if st.button('Evaluate suitability',type='primary',use_container_width=True):
 if not resume_text.strip() or not job_description.strip(): st.error('Please provide both resume text and job description.')
 else:
  try:
   result=predict(resume_text,job_description)
   st.divider(); st.subheader('Prediction')
   c1,c2,c3=st.columns(3)
   c1.metric('Matching score',f"{result['matching_score']} / 100")
   c2.metric('Suitability',result['suitability'])
   c3.metric('Recognized skill overlap',f"{result['recognized_skill_overlap']:.0%}" if result['recognized_skill_overlap'] is not None else 'Not detected')
   st.progress(result['matching_score']/100)
   left,right=st.columns(2)
   with left:
    st.markdown('**Matched skills**')
    if result['matched_skills']:
     for skill in result['matched_skills']:
      st.markdown(f"- {skill}")
    else:
     st.write('None recognized')

    st.markdown('**Missing recognized skills**')
    if result['missing_mandatory_requirements']:
     for skill in result['missing_mandatory_requirements']:
      st.markdown(f"- {skill}")
    else:
     st.write('None detected')

   with right:
    st.markdown('**Experience assessment**')
    st.write(result['experience_assessment'])
    st.markdown('**Qualification assessment**')
    st.write(result['qualification_assessment'])

   st.markdown('**Why this prediction?**')
   for x in result['prediction_explanation']:
    st.write(f'• {x}')

   st.markdown('**Limitations / caution**')
   for x in result['caveats']:
    st.warning(x)

   st.download_button(
    'Download result JSON',
    data=__import__('json').dumps(result,indent=2),
    file_name='candidate_match_result.json',
    mime='application/json'
   )
  except FileNotFoundError as e: st.error(str(e))
  except Exception as e: st.exception(e)
