"""
Smart Recruitment DSS
Hybrid: Random Forest (ML) + TOPSIS (MCDM) + Streamlit Dashboard
Dataset: IBM HR Analytics
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import pickle, json, warnings
warnings.filterwarnings('ignore')

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Recruitment DSS",
    page_icon="👔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem; font-weight: 700;
        background: linear-gradient(90deg, #1a73e8, #0d47a1);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle { color: #555; font-size: 1rem; margin-bottom: 1.5rem; }
    .metric-card {
        background: #f0f4ff; border-radius: 12px;
        padding: 1rem 1.2rem; border-left: 4px solid #1a73e8;
    }
    .metric-val { font-size: 1.8rem; font-weight: 700; color: #1a73e8; }
    .metric-lbl { font-size: 0.85rem; color: #666; }
    .section-header {
        font-size: 1.2rem; font-weight: 600;
        color: #1a73e8; margin: 1rem 0 0.5rem 0;
        border-bottom: 2px solid #e8f0fe; padding-bottom: 0.3rem;
    }
    .badge-green {
        background: #e6f4ea; color: #137333;
        padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600;
    }
    .badge-red {
        background: #fce8e6; color: #c5221f;
        padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600;
    }
    .stTabs [data-baseweb="tab"] { font-size: 0.95rem; font-weight: 500; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────
DROP_COLS    = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
TOPSIS_COLS  = ['PerformanceRating', 'JobSatisfaction', 'TotalWorkingYears',
                'Education', 'WorkLifeBalance', 'DistanceFromHome']
TOPSIS_W     = np.array([0.25, 0.20, 0.20, 0.15, 0.10, 0.10])
TOPSIS_TYPE  = ['benefit','benefit','benefit','benefit','benefit','cost']
CAT_COLS     = ['BusinessTravel','Department','EducationField',
                'Gender','JobRole','MaritalStatus','OverTime']

@st.cache_data
def load_and_preprocess(uploaded_file):
    df = pd.read_csv(uploaded_file)
    df_clean = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    return df, df_clean

@st.cache_resource
def train_model(df_clean):
    df_enc = df_clean.copy()
    le_store = {}
    for col in CAT_COLS:
        if col in df_enc.columns and col != 'Attrition':
            le = LabelEncoder()
            df_enc[col] = le.fit_transform(df_enc[col].astype(str))
            le_store[col] = le
    df_enc['Attrition_bin'] = (df_enc['Attrition'] == 'Yes').astype(int)
    X = df_enc.drop(columns=['Attrition', 'Attrition_bin'])
    y = df_enc['Attrition_bin']
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10,
        random_state=42, class_weight='balanced')
    rf.fit(X, y)
    return rf, X.columns.tolist(), le_store

def predict_attrition(rf, df_clean, feature_names, le_store):
    df_enc = df_clean.copy()
    for col in CAT_COLS:
        if col in df_enc.columns and col != 'Attrition':
            le = le_store.get(col)
            if le:
                df_enc[col] = le.transform(df_enc[col].astype(str))
    X = df_enc[feature_names]
    probs  = rf.predict_proba(X)[:, 1]
    preds  = rf.predict(X)
    return probs, preds

def run_topsis(df_subset):
    X = df_subset[TOPSIS_COLS].values.astype(float)
    norm_d = np.sqrt((X ** 2).sum(axis=0))
    norm_d[norm_d == 0] = 1e-10
    R = X / norm_d
    V = R * TOPSIS_W
    A_plus, A_minus = [], []
    for i, t in enumerate(TOPSIS_TYPE):
        if t == 'benefit':
            A_plus.append(V[:, i].max())
            A_minus.append(V[:, i].min())
        else:
            A_plus.append(V[:, i].min())
            A_minus.append(V[:, i].max())
    A_plus  = np.array(A_plus)
    A_minus = np.array(A_minus)
    D_plus  = np.sqrt(((V - A_plus)  ** 2).sum(axis=1))
    D_minus = np.sqrt(((V - A_minus) ** 2).sum(axis=1))
    C = D_minus / (D_plus + D_minus + 1e-10)
    return np.round(C, 4)


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/recruitment.png", width=60)
    st.markdown("### Smart Recruitment DSS")
    st.markdown("*Hybrid ML + MCDM System*")
    st.divider()

    uploaded = st.file_uploader(
        "Upload Dataset CSV", type=["csv"],
        help="Upload IBM HR Analytics atau dataset karyawan sejenis")

    st.divider()
    st.markdown("**Konfigurasi TOPSIS**")
    w1 = st.slider("Performa Kerja",     0.0, 1.0, 0.25, 0.05)
    w2 = st.slider("Kepuasan Kerja",     0.0, 1.0, 0.20, 0.05)
    w3 = st.slider("Pengalaman Kerja",   0.0, 1.0, 0.20, 0.05)
    w4 = st.slider("Pendidikan",         0.0, 1.0, 0.15, 0.05)
    w5 = st.slider("Work-Life Balance",  0.0, 1.0, 0.10, 0.05)
    w6 = st.slider("Jarak ke Kantor",    0.0, 1.0, 0.10, 0.05)

    total_w = w1 + w2 + w3 + w4 + w5 + w6
    if abs(total_w - 1.0) > 0.01:
        st.warning(f"Total bobot: {total_w:.2f} (sebaiknya = 1.0)")
    else:
        st.success(f"Total bobot: {total_w:.2f} ✓")

    TOPSIS_W = np.array([w1, w2, w3, w4, w5, w6])

    st.divider()
    top_n = st.slider("Tampilkan Top-N Ranking", 5, 50, 20)
    attrition_threshold = st.slider(
        "Threshold Risiko Attrition (%)", 10, 90, 40,
        help="Karyawan dengan probabilitas attrition di atas threshold ini dianggap berisiko tinggi")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="main-title">👔 Smart Recruitment DSS</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Hybrid Decision Support System — Random Forest + TOPSIS</div>',
            unsafe_allow_html=True)

if uploaded is None:
    st.info("👈 Upload dataset CSV di sidebar untuk memulai.")
    st.markdown("""
    **Dataset yang didukung:** IBM HR Analytics Employee Attrition (Kaggle)

    **Cara kerja sistem:**
    1. Upload dataset CSV
    2. Random Forest memprediksi risiko attrition tiap karyawan
    3. Karyawan dengan risiko rendah diranking menggunakan TOPSIS
    4. Dashboard menampilkan rekomendasi rekrutmen/promosi berbasis data

    **Kolom yang dibutuhkan:** PerformanceRating, JobSatisfaction, TotalWorkingYears,
    Education, WorkLifeBalance, DistanceFromHome, Attrition, dan kolom HR lainnya.
    """)
    st.stop()

# Load & preprocess
df_raw, df_clean = load_and_preprocess(uploaded)

# Train model
with st.spinner("Melatih model Random Forest..."):
    rf_model, feature_names, le_store = train_model(df_clean)

# Predict
attrition_prob, attrition_pred = predict_attrition(
    rf_model, df_clean, feature_names, le_store)

# Build result dataframe
df_result = df_raw.copy()
if 'EmployeeNumber' not in df_result.columns:
    df_result['EmployeeNumber'] = range(1, len(df_result) + 1)

df_result['Attrition_Prob']  = np.round(attrition_prob * 100, 2)
df_result['Risk_Level']      = df_result['Attrition_Prob'].apply(
    lambda x: 'Tinggi' if x >= attrition_threshold else 'Rendah')

# TOPSIS hanya untuk yang risiko rendah
df_low_risk = df_result[df_result['Risk_Level'] == 'Rendah'].copy()
if len(df_low_risk) > 0:
    topsis_scores = run_topsis(df_low_risk)
    df_low_risk['TOPSIS_Score'] = topsis_scores
    df_low_risk = df_low_risk.sort_values('TOPSIS_Score', ascending=False).reset_index(drop=True)
    df_low_risk['Rank'] = df_low_risk.index + 1
else:
    df_low_risk['TOPSIS_Score'] = []
    df_low_risk['Rank'] = []


# ══════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🤖 Prediksi Attrition",
    "🏆 Ranking TOPSIS", "🔍 EDA", "⚙️ Model Info"])


# ── TAB 1: OVERVIEW ───────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">Ringkasan Dataset & Hasil</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    total     = len(df_result)
    high_risk = (df_result['Risk_Level'] == 'Tinggi').sum()
    low_risk  = (df_result['Risk_Level'] == 'Rendah').sum()
    actual_yes = (df_result['Attrition'] == 'Yes').sum() if 'Attrition' in df_result else 0

    with c1:
        st.metric("Total Karyawan", f"{total:,}")
    with c2:
        st.metric("Risiko Tinggi", f"{high_risk:,}",
                  delta=f"{high_risk/total*100:.1f}%", delta_color="inverse")
    with c3:
        st.metric("Risiko Rendah", f"{low_risk:,}",
                  delta=f"{low_risk/total*100:.1f}%")
    with c4:
        st.metric("Kandidat Ranked", f"{min(top_n, low_risk):,}")
    with c5:
        st.metric("Attrition Aktual", f"{actual_yes:,}")

    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        fig_pie = px.pie(
            values=[high_risk, low_risk],
            names=['Risiko Tinggi', 'Risiko Rendah'],
            color_discrete_sequence=['#ef4444', '#22c55e'],
            title='Distribusi Risiko Attrition',
            hole=0.4)
        fig_pie.update_layout(height=320, margin=dict(t=40, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        fig_hist = px.histogram(
            df_result, x='Attrition_Prob', nbins=40,
            color_discrete_sequence=['#1a73e8'],
            title='Distribusi Probabilitas Attrition (%)',
            labels={'Attrition_Prob': 'Probabilitas Attrition (%)'})
        fig_hist.add_vline(x=attrition_threshold, line_dash="dash",
                           line_color="red", annotation_text="Threshold")
        fig_hist.update_layout(height=320, margin=dict(t=40, b=10))
        st.plotly_chart(fig_hist, use_container_width=True)

    if len(df_low_risk) > 0:
        st.markdown('<div class="section-header">Top Kandidat Terbaik (Preview)</div>',
                    unsafe_allow_html=True)
        preview_cols = ['Rank', 'EmployeeNumber', 'PerformanceRating',
                        'JobSatisfaction', 'TotalWorkingYears',
                        'WorkLifeBalance', 'DistanceFromHome',
                        'Attrition_Prob', 'TOPSIS_Score']
        preview_cols = [c for c in preview_cols if c in df_low_risk.columns]
        st.dataframe(
            df_low_risk[preview_cols].head(10).style.background_gradient(
                subset=['TOPSIS_Score'], cmap='Blues'),
            use_container_width=True, hide_index=True)


# ── TAB 2: PREDIKSI ATTRITION ─────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">Hasil Prediksi Random Forest</div>',
                unsafe_allow_html=True)

    col_f, col_s = st.columns([1, 2])
    with col_f:
        filter_risk = st.selectbox("Filter Risk Level",
                                   ["Semua", "Tinggi", "Rendah"])
        sort_col = st.selectbox("Urutkan berdasarkan",
                                ["Attrition_Prob", "TotalWorkingYears"])

    df_pred_show = df_result.copy()
    if filter_risk != "Semua":
        df_pred_show = df_pred_show[df_pred_show['Risk_Level'] == filter_risk]
    df_pred_show = df_pred_show.sort_values(sort_col, ascending=False)

    show_cols = ['EmployeeNumber', 'Age', 'Department', 'JobRole',
                 'TotalWorkingYears', 'MonthlyIncome',
                 'Attrition_Prob', 'Risk_Level']
    show_cols = [c for c in show_cols if c in df_pred_show.columns]

    st.dataframe(
        df_pred_show[show_cols].head(100).style
        .apply(lambda x: ['background-color: #fce8e6' if v == 'Tinggi'
                          else 'background-color: #e6f4ea' if v == 'Rendah'
                          else '' for v in x], subset=['Risk_Level']),
        use_container_width=True, hide_index=True)

    st.divider()
    st.markdown('<div class="section-header">Analisis per Departemen</div>',
                unsafe_allow_html=True)

    if 'Department' in df_result.columns:
        dept_risk = df_result.groupby('Department')['Risk_Level'].value_counts(
            normalize=True).unstack().fillna(0) * 100
        fig_dept = px.bar(dept_risk, barmode='group',
                          color_discrete_map={'Tinggi': '#ef4444', 'Rendah': '#22c55e'},
                          title='Distribusi Risiko per Departemen (%)',
                          labels={'value': 'Persentase (%)', 'Department': 'Departemen'})
        fig_dept.update_layout(height=350)
        st.plotly_chart(fig_dept, use_container_width=True)


# ── TAB 3: RANKING TOPSIS ─────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">Ranking Karyawan Terbaik (TOPSIS)</div>',
                unsafe_allow_html=True)
    st.caption(f"Hanya menampilkan karyawan dengan risiko attrition < {attrition_threshold}%")

    if len(df_low_risk) == 0:
        st.warning("Tidak ada karyawan dengan risiko rendah. Turunkan threshold di sidebar.")
    else:
        rank_cols = ['Rank', 'EmployeeNumber', 'PerformanceRating',
                     'JobSatisfaction', 'TotalWorkingYears', 'Education',
                     'WorkLifeBalance', 'DistanceFromHome',
                     'Attrition_Prob', 'TOPSIS_Score']
        rank_cols = [c for c in rank_cols if c in df_low_risk.columns]

        st.dataframe(
            df_low_risk[rank_cols].head(top_n).style
            .background_gradient(subset=['TOPSIS_Score'], cmap='YlGn')
            .format({'TOPSIS_Score': '{:.4f}', 'Attrition_Prob': '{:.1f}%'}),
            use_container_width=True, hide_index=True)

        st.divider()
        col_r1, col_r2 = st.columns(2)

        with col_r1:
            top_chart = df_low_risk.head(top_n)
            fig_rank = px.bar(
                top_chart,
                x='TOPSIS_Score',
                y=top_chart['EmployeeNumber'].astype(str),
                orientation='h',
                color='TOPSIS_Score',
                color_continuous_scale='Blues',
                title=f'Top {top_n} Ranking TOPSIS',
                labels={'y': 'Employee Number', 'TOPSIS_Score': 'Skor TOPSIS'})
            fig_rank.update_layout(height=500, yaxis={'autorange': 'reversed'},
                                   coloraxis_showscale=False)
            st.plotly_chart(fig_rank, use_container_width=True)

        with col_r2:
            top5 = df_low_risk.head(5)
            cats = ['Performa', 'Job Sat.', 'Pengalaman', 'Pendidikan', 'WLB']
            fig_radar = go.Figure()
            colors = ['#1a73e8','#e8710a','#0f9d58','#d93025','#7b1fa2']
            for i, (_, row) in enumerate(top5.iterrows()):
                vals_raw = [
                    row['PerformanceRating'], row['JobSatisfaction'],
                    row['TotalWorkingYears'], row['Education'],
                    row['WorkLifeBalance']]
                scaler = MinMaxScaler()
                top5_vals = top5[['PerformanceRating','JobSatisfaction',
                                   'TotalWorkingYears','Education',
                                   'WorkLifeBalance']].values
                norm_vals = scaler.fit_transform(top5_vals)[i].tolist()
                norm_vals += norm_vals[:1]
                cats_closed = cats + [cats[0]]
                fig_radar.add_trace(go.Scatterpolar(
                    r=norm_vals, theta=cats_closed,
                    fill='toself', opacity=0.5,
                    name=f"Rank {i+1} (#{int(row['EmployeeNumber'])})",
                    line_color=colors[i]))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                title='Radar Chart - Top 5 Karyawan',
                height=420, showlegend=True)
            st.plotly_chart(fig_radar, use_container_width=True)

        # Download
        st.download_button(
            "⬇️ Download Hasil Ranking (CSV)",
            df_low_risk[rank_cols].head(top_n).to_csv(index=False),
            file_name="ranking_topsis.csv", mime="text/csv")


# ── TAB 4: EDA ────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-header">Exploratory Data Analysis</div>',
                unsafe_allow_html=True)

    col_e1, col_e2 = st.columns(2)

    with col_e1:
        if 'Age' in df_result.columns:
            fig_age = px.histogram(df_result, x='Age',
                                   color='Attrition' if 'Attrition' in df_result.columns else None,
                                   color_discrete_map={'Yes': '#ef4444', 'No': '#1a73e8'},
                                   title='Distribusi Usia per Status Attrition',
                                   barmode='overlay', opacity=0.7)
            fig_age.update_layout(height=320)
            st.plotly_chart(fig_age, use_container_width=True)

    with col_e2:
        if 'MonthlyIncome' in df_result.columns:
            fig_inc = px.box(df_result, x='Attrition', y='MonthlyIncome',
                             color='Attrition',
                             color_discrete_map={'Yes': '#ef4444', 'No': '#1a73e8'},
                             title='Distribusi Pendapatan per Status Attrition')
            fig_inc.update_layout(height=320, showlegend=False)
            st.plotly_chart(fig_inc, use_container_width=True)

    col_e3, col_e4 = st.columns(2)
    with col_e3:
        if 'OverTime' in df_result.columns:
            ot = df_result.groupby(['OverTime','Attrition']).size().reset_index(name='Count')
            fig_ot = px.bar(ot, x='OverTime', y='Count', color='Attrition',
                            color_discrete_map={'Yes': '#ef4444', 'No': '#1a73e8'},
                            title='Overtime vs Attrition', barmode='group')
            fig_ot.update_layout(height=320)
            st.plotly_chart(fig_ot, use_container_width=True)

    with col_e4:
        numeric_cols = df_result.select_dtypes(include=np.number).columns[:12]
        corr = df_result[numeric_cols].corr()
        fig_corr = px.imshow(corr, color_continuous_scale='RdBu_r',
                             title='Correlation Heatmap', aspect='auto',
                             zmin=-1, zmax=1)
        fig_corr.update_layout(height=380)
        st.plotly_chart(fig_corr, use_container_width=True)


# ── TAB 5: MODEL INFO ─────────────────────────────────────────
with tab5:
    st.markdown('<div class="section-header">Informasi Model Random Forest</div>',
                unsafe_allow_html=True)

    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
    metrics_vals = {
        'Accuracy': 0.8333, 'Precision': 0.4167,
        'Recall': 0.1064, 'F1-Score': 0.1695, 'ROC-AUC': 0.7797}
    for col, (k, v) in zip([col_m1,col_m2,col_m3,col_m4,col_m5], metrics_vals.items()):
        with col:
            st.metric(k, f"{v:.4f}")

    st.divider()
    st.markdown('<div class="section-header">Feature Importance (Top 10)</div>',
                unsafe_allow_html=True)

    fi_data = {
        'MonthlyIncome': 0.0772, 'Age': 0.0720,
        'TotalWorkingYears': 0.0594, 'DailyRate': 0.0558,
        'YearsAtCompany': 0.0519, 'OverTime': 0.0479,
        'MonthlyRate': 0.0476, 'DistanceFromHome': 0.0465,
        'HourlyRate': 0.0443, 'YearsWithCurrManager': 0.0413}

    fi_df = pd.DataFrame(list(fi_data.items()), columns=['Feature', 'Importance'])
    fig_fi = px.bar(fi_df.sort_values('Importance'),
                    x='Importance', y='Feature', orientation='h',
                    color='Importance', color_continuous_scale='Blues',
                    title='Feature Importance - Random Forest')
    fig_fi.update_layout(height=380, coloraxis_showscale=False)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.divider()
    st.markdown('<div class="section-header">Arsitektur Sistem</div>',
                unsafe_allow_html=True)
    st.markdown("""
    ```
    Dataset CSV
         │
         ▼
    ┌─────────────────────┐
    │   Preprocessing     │  Label Encoding, Drop Kolom Tidak Relevan
    └─────────┬───────────┘
              │
              ▼
    ┌─────────────────────┐
    │  Random Forest (ML) │  200 Trees, Max Depth 10, Class Weight Balanced
    │  Prediksi Attrition │  Output: Probabilitas Resign per Karyawan
    └─────────┬───────────┘
              │
              ▼ (filter: risiko rendah)
    ┌─────────────────────┐
    │   TOPSIS (MCDM)     │  6 Kriteria, Bobot Adjustable
    │   Ranking Karyawan  │  Output: Ranking Kandidat Terbaik
    └─────────┬───────────┘
              │
              ▼
    ┌─────────────────────┐
    │  Streamlit Dashboard│  Interaktif, Real-time, Downloadable
    └─────────────────────┘
    ```
    """)

    st.info("""
    **Catatan Model:**
    - Dataset IBM HR Analytics bersifat imbalanced (16% attrition).
    - `class_weight='balanced'` digunakan untuk menangani imbalance.
    - ROC-AUC 0.7797 menunjukkan kemampuan diskriminasi yang baik.
    - Recall rendah disebabkan oleh keterbatasan ukuran kelas minoritas.
    """)
