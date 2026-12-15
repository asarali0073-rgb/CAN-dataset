"""CAN-bus Intrusion Detection — Streamlit app using the 4 saved best models.
Run:  streamlit run app.py
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

from can_preprocess import FEATURES, preprocess, read_raw

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, 'models')
ATTACKS = ['DoS', 'Fuzzy', 'Gear', 'RPM']
CLASSES = ['Normal'] + ATTACKS
COLORS = {'Normal': '#9aa5b1', 'DoS': '#d64545', 'Fuzzy': '#e8a33d', 'Gear': '#3b7dd8', 'RPM': '#7b4fc9'}
DATA_FILES = {'normal_run_data.csv': None, 'DoS_dataset.csv': 'DoS', 'Fuzzy_dataset.csv': 'Fuzzy',
              'gear_dataset.csv': 'Gear', 'RPM_dataset.csv': 'RPM'}

st.set_page_config(page_title='CAN Bus Intrusion Detection', page_icon='🚗', layout='wide')


@st.cache_resource
def load_models():
    models, info = {}, {}
    for a in ATTACKS:
        models[a] = joblib.load(os.path.join(MODEL_DIR, f'{a}_model.pkl'))
        info[a] = json.load(open(os.path.join(MODEL_DIR, f'{a}_model_info.json')))
    return models, info


@st.cache_data(show_spinner=False)
def load_slice(path, skip, nrows):
    return preprocess(read_raw(path, skip=skip, nrows=nrows))


def detect(df, models, threshold):
    X = df[FEATURES].astype(np.float32)
    probs = pd.DataFrame({a: models[a].predict_proba(X)[:, 1] for a in ATTACKS}, index=df.index)
    top = probs.idxmax(axis=1)
    pred = np.where(probs.max(axis=1) >= threshold, top, 'Normal')
    return probs, pred


models, info = load_models()

# ---------------- sidebar ----------------
st.sidebar.title('🚗 CAN Bus IDS')
st.sidebar.caption('Detects DoS, Fuzzy, Gear-spoofing and RPM-spoofing attacks on CAN-bus traffic.')
st.sidebar.subheader('Loaded models')
st.sidebar.dataframe(pd.DataFrame([{'model': f'{a}_model.pkl', 'algorithm': info[a]['algorithm'],
                                    'test acc': f"{info[a]['accuracy']:.4%}"} for a in ATTACKS]),
                     hide_index=True, use_container_width=True)
threshold = st.sidebar.slider('Attack probability threshold', 0.05, 0.95, 0.5, 0.05)

# ---------------- input ----------------
st.title('CAN Bus Intrusion Detection')
src = st.radio('Data source', ['Use a dataset file', 'Upload a CAN log (CSV)'], horizontal=True)

df, true_type, label = None, None, ''
if src == 'Use a dataset file':
    avail = [f for f in DATA_FILES if os.path.exists(os.path.join(BASE, f))]
    c1, c2, c3 = st.columns([2, 1, 1])
    fname = c1.selectbox('File', avail, index=avail.index('DoS_dataset.csv') if 'DoS_dataset.csv' in avail else 0)
    skip = c2.number_input('Start at row', 0, 4_000_000, 0, 10_000)
    nrows = c3.number_input('Number of rows', 1_000, 300_000, 50_000, 10_000)
    if st.button('Run detection', type='primary'):
        st.session_state['job'] = ('file', fname, int(skip), int(nrows))
else:
    up = st.file_uploader('CAN log CSV: Timestamp, ID, DLC, D0..D7[, Label]  (hex values)', type=['csv'])
    if up is not None and st.button('Run detection', type='primary'):
        st.session_state['job'] = ('upload', up.name, up.getvalue())

job = st.session_state.get('job')
if job is None:
    st.info('Choose a source and press **Run detection**.')
    st.stop()

t0 = time.time()
with st.spinner('Preprocessing frames…'):
    if job[0] == 'file':
        _, fname, skip, nrows = job
        df = load_slice(os.path.join(BASE, fname), skip, nrows)
        true_type = DATA_FILES[fname]
        label = f'{fname} — rows {skip:,} to {skip + len(df):,}'
    else:
        import io
        df = preprocess(read_raw(io.BytesIO(job[2])))
        label = job[1]
if df.empty:
    st.error('No valid CAN frames found in this input.')
    st.stop()

with st.spinner('Running the 4 detectors…'):
    probs, pred = detect(df, models, threshold)
df['prediction'] = pred
elapsed = time.time() - t0

# ---------------- results ----------------
st.subheader(f'Results: {label}')
counts = pd.Series(pred).value_counts().reindex(CLASSES, fill_value=0)
n_attack = int((pred != 'Normal').sum())
cols = st.columns(3)
cols[0].metric('Frames analysed', f'{len(df):,}', f'{elapsed:.1f}s', delta_color='off')
cols[1].metric('Flagged as attack', f'{n_attack:,}', f'{n_attack / len(df):.2%}', delta_color='off')
cols[2].metric('Normal', f'{counts["Normal"]:,}')
cols = st.columns(4)
for c, a in zip(cols, ATTACKS):
    c.metric(f'{a} frames', f'{counts[a]:,}')

if n_attack == 0:
    st.success('✅ No attack detected — traffic looks normal.')
else:
    main = counts[ATTACKS].idxmax()
    st.error(f'🚨 Attack detected — mostly **{main}** ({counts[main]:,} frames).')

# accuracy vs ground truth
if 'true_attack' in df:
    truth = np.where(df['true_attack'] == 1, true_type or 'Attack', 'Normal')
    y_bin, p_bin = df['true_attack'].to_numpy(), (pred != 'Normal').astype(int)
    st.markdown('#### Accuracy against the R/T labels in the file')
    m = st.columns(4)
    m[0].metric('Accuracy', f'{accuracy_score(y_bin, p_bin):.2%}')
    m[1].metric('Precision', f'{precision_score(y_bin, p_bin, zero_division=0):.2%}')
    m[2].metric('Recall', f'{recall_score(y_bin, p_bin, zero_division=0):.2%}')
    m[3].metric('F1', f'{f1_score(y_bin, p_bin, zero_division=0):.2%}')
    if true_type is not None or y_bin.sum() == 0:
        labs = ['Normal'] + ([true_type] if true_type else [])
        labs += [c for c in ATTACKS if c not in labs and (pred == c).any()]
        cm = confusion_matrix(truth, pred, labels=labs)
        fig = px.imshow(cm, x=labs, y=labs, text_auto=True, color_continuous_scale='Blues',
                        labels=dict(x='Predicted', y='True', color='frames'), title='Confusion matrix')
        fig.update_layout(height=360, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

c1, c2 = st.columns([1, 2])
with c1:
    bar_df = pd.DataFrame({'class': counts.index, 'frames': counts.values})
    fig = px.bar(bar_df, x='class', y='frames', color='class', color_discrete_map=COLORS, text='frames',
                 title='Frames per predicted class')
    fig.update_traces(textposition='outside', textangle=0)
    fig.update_layout(showlegend=False, height=380, xaxis_title='', yaxis_title='frames')
    st.plotly_chart(fig, use_container_width=True)
with c2:
    plot_df = df.assign(time=df['Timestamp'] - df['Timestamp'].iloc[0])
    if len(plot_df) > 20_000:
        plot_df = plot_df.sample(20_000, random_state=0).sort_values('time')
    plot_df['ID_hex'] = plot_df['ID'].map(lambda x: f'0x{x:03x}')
    fig = px.scatter(plot_df, x='time', y='ID', color='prediction', color_discrete_map=COLORS,
                     category_orders={'prediction': CLASSES}, hover_data=['ID_hex', 'DLC', 'dt_same_id'],
                     title='Timeline: CAN ID vs time, coloured by prediction', opacity=0.6)
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(height=380, xaxis_title='seconds from start', yaxis_title='CAN ID (decimal)')
    st.plotly_chart(fig, use_container_width=True)

# attack rate over time
bins = pd.cut(df['Timestamp'] - df['Timestamp'].iloc[0], bins=min(100, max(10, len(df) // 500)))
rate = pd.crosstab(bins, df['prediction']).reindex(columns=CLASSES, fill_value=0)
rate.index = [round(i.mid, 2) for i in rate.index]
present = [a for a in ATTACKS if rate[a].sum() > 0] or ATTACKS
fig = px.area(rate[present], color_discrete_map=COLORS, title='Detected attack frames over time')
fig.update_layout(height=300, xaxis_title='seconds from start', yaxis_title='frames', legend_title='')
st.plotly_chart(fig, use_container_width=True)

# frame table
st.markdown('#### Frames')
only_att = st.checkbox('Show only flagged frames', value=n_attack > 0)
show = df.join(probs.add_prefix('p_')).copy()
show['ID'] = show['ID'].map(lambda x: f'0x{x:03x}')
if only_att:
    show = show[show['prediction'] != 'Normal']
cols_order = ['Timestamp', 'ID', 'DLC'] + [f'D{i}' for i in range(8)] + ['dt_same_id', 'prediction'] + \
             [f'p_{a}' for a in ATTACKS] + (['true_attack'] if 'true_attack' in show else [])
st.dataframe(show[cols_order].head(5000), use_container_width=True, height=320,
             column_config={f'p_{a}': st.column_config.ProgressColumn(f'P({a})', min_value=0, max_value=1, format='%.2f')
                            for a in ATTACKS})
st.caption(f'Showing up to 5,000 of {len(show):,} rows.')
st.download_button('Download all predictions (CSV)', df.join(probs.add_prefix('p_')).to_csv(index=False),
                   file_name='can_ids_predictions.csv', mime='text/csv')
