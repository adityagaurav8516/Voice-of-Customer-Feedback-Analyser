from pathlib import Path
import sys
import hashlib
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from voc import storage
from voc.filters import apply_filters, render_filters
from voc.llm import render_api_key_sidebar
from voc.summary import metrics, generate

st.title('Executive Summary')
render_api_key_sidebar()
df = st.session_state.get('filtered_feedback')
if df is None:
    stored_df = storage.get_analysed_df()
    if not stored_df.empty and stored_df['is_analysed'].any():
        st.sidebar.caption(f"Source: `SQLite ({len(stored_df)} rows)`")
        selected_filters = render_filters(stored_df)
        df = apply_filters(stored_df, selected_filters)
        pending_count = int((~df['is_empty'] & ~df['is_analysed']).sum())
        if pending_count > 0:
            st.warning(
                f"{pending_count} non-empty comment(s) are not yet analysed; "
                "summarizing analysed comments only."
            )
            df = df[df['is_analysed']].copy()
    else:
        st.info('Waiting for analysed feedback. Run AI analysis on Upload & Analyse, upload an analysed CSV, or select the preview.')
        file = st.file_uploader('Analysed CSV',type='csv',key='summary_csv')
        if file is not None:
            try:
                df = pd.read_csv(file)
            except Exception:
                st.error('Could not read this CSV.')
                st.stop()
        elif st.checkbox('Preview six manually labelled examples'):
            st.warning('Development preview only. These labels are manual.')
            df = pd.read_csv(ROOT/'customer_feedback.csv')
            labels = {'FB090':('negative','Payments'),'FB191':('negative','Payments'),
                      'FB113':('negative','App'),'FB068':('negative','Delivery'),
                      'FB017':('positive','Delivery'),'FB185':('mixed','Food Quality')}
            df = df[df.feedback_id.isin(labels)].copy()
            df['sentiment'] = df.feedback_id.map(lambda k:labels[k][0])
            df['theme'] = df.feedback_id.map(lambda k:labels[k][1])
        else:
            st.stop()
        if 'city' in df:
            city = st.selectbox('Preview city',['All']+sorted(df.city.dropna().unique()))
            if city != 'All':
                df = df[df.city == city]
try:
    m = metrics(df)
except ValueError as exc:
    st.warning(str(exc))
    st.stop()

for col,k in zip(st.columns(4), ('total','positive','negative','mixed')):
    col.metric(k.title(),m[k])
if not m['issues']:
    st.info('No negative feedback in the current selection.')
    st.stop()
st.subheader('Top complaints')
for issue in m['issues']:
    st.write(issue['theme'], '·', issue['count'], 'negative comments')
signature = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
if st.session_state.get('summary_signature') != signature:
    st.session_state.pop('summary_text',None)
    st.session_state.summary_signature = signature
if st.button('Generate executive summary',type='primary'):
    st.session_state.pop('summary_text',None)
    try:
        with st.spinner('Writing summary…'):
            st.session_state.summary_text = generate(m)
    except ValueError as exc:
        st.error(str(exc))
    except Exception:
        st.error('Generation failed. Check configuration and retry.')
if 'summary_text' in st.session_state:
    text = st.session_state.summary_text
    st.text(text)
    st.download_button('Download summary',text,'QuickBite.txt','text/plain')
