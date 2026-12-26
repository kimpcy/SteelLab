from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from steel import FEATURES
from dashboard_core import screen
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'advanced_results'
st.set_page_config(page_title='SteelLab | Materials Informatics',layout='wide')
st.title('SteelLab — Steel Property Explorer')
st.caption('Composition-based screening • Experimental dataset • Research prototype')
@st.cache_data
def load_data():
    return pd.read_csv(ROOT/'data/steel_strength.csv'),pd.read_csv(OUT/'metrics.csv'),json.loads((OUT/'summary.json').read_text())
@st.cache_resource
def load_models():
    return joblib.load(OUT/'models.joblib')
ref,metrics,summary=load_data()
a,b,c=st.columns(3)
a.metric('Dataset rows',summary['rows']);b.metric('Search candidates',summary['pool']);c.metric('Paired search runs',summary['seeds'])
predict,validation,search=st.tabs(['Composition predictor','Model validation','Strength–ductility search'])
with predict:
    st.write('Choose an observed composition as a starting point, then edit elemental weight percentages.')
    row=st.selectbox('Reference row',range(len(ref)),format_func=lambda i:f'Sample {i+1}')
    with st.form(f'composition_{row}'):
        cols=st.columns(3);values={}
        for i,f in enumerate(FEATURES):
            values[f]=cols[i%3].number_input(f'{f.upper()} (wt%)',min_value=float(ref[f].min()),max_value=float(ref[f].max()),value=float(ref.iloc[row][f]),format='%.5f',key=f'{row}_{f}')
        submit=st.form_submit_button('Predict properties')
    if submit:
        try:
            result,distance=screen(values,ref,load_models())
            for col,(k,v) in zip(st.columns(3),result.items()): col.metric(k.title(),f'{v:.2f} '+('%' if k=='elongation' else 'MPa'))
            st.write(f'Nearest observed composition distance (range-normalized): {distance:.4f}')
            st.caption('Distance is descriptive, not a validated applicability threshold. No prediction intervals are available.')
            st.download_button('Download prediction CSV',pd.DataFrame([{**values,**result}]).to_csv(index=False),'prediction.csv','text/csv')
        except Exception as e: st.error(f'Prediction failed: {e}. If model versions differ, run advanced.py locally and restart.')
    st.warning('Screening only: heat treatment and microstructure are absent. Do not use for engineering design or safety decisions.')
with validation:
    st.dataframe(metrics,use_container_width=True)
    target=st.selectbox('Property',metrics.target.unique())
    st.image(str(OUT/(target.replace(' ','_')+'.png')))
    imp=pd.read_csv(OUT/'importance.csv').query('target == @target').set_index('feature')['importance'].sort_values(ascending=False)
    st.bar_chart(imp);st.caption('Held-out permutation importance; not causal. MAE units are MPa or percentage points.')
with search:
    a,b,c=st.columns(3);a.metric('Bayesian wins',summary['wins']);b.metric('Random wins',summary['seeds']-summary['wins']-summary['ties']);c.metric('Ties',summary['ties'])
    st.image(str(OUT/'search.png'));st.image(str(OUT/'pareto.png'))
    st.dataframe(pd.read_csv(OUT/'pareto.csv'),use_container_width=True)
    st.download_button('Download observed Pareto candidates',(OUT/'pareto.csv').read_bytes(),'pareto.csv','text/csv')
    st.info('Retrospective search of existing compositions; Bayesian superiority was not demonstrated. Utility weights are illustrative.')
