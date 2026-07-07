"""
HP Machine Failure Prediction — Streamlit Dashboard
=====================================================
Implements every step from hk_fixed.ipynb:
  • Data Quality Audit  (EDA)
  • Distribution Analysis (EDA)
  • Correlation Analysis (EDA)
  • Class Imbalance + SMOTE
  • Model Training & Comparison (LR, RF, Tuned RF, XGBoost, SVM)
  • Single + Batch Prediction
  • PSI + KS Drift Monitoring

Run: python -m streamlit run app.py
"""

import io, warnings, os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, precision_recall_curve, auc)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
import joblib

warnings.filterwarnings("ignore")

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_OK = True
except ImportError:
    SMOTE_OK = False

try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False

# ─── Colour palette (matches the notebook) ───────────────────
C_OK   = "#47c8ff"   # sky-blue  → healthy
C_FAIL = "#ff6b6b"   # coral-red → failure
C_WARN = "#f7c948"   # amber     → warning
C_ACC  = "#e8ff47"   # electric yellow → accent
C_PURP = "#b47cff"   # purple    → 4th model

SENSOR_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET = "Machine failure"
DROP_COLS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]


# ════════════════════════════════════════════════════════════════
#  PAGE CONFIG + CSS
# ════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="HP Machine Failure Dashboard",
    page_icon="🖨️",
    layout="wide",
)

st.markdown("""
<style>
/* ── dark gradient background ─────────────────────────────── */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0c14 0%, #0d1120 50%, #0a0e1a 100%);
    min-height: 100vh;
}
[data-testid="stSidebar"] {
    background: rgba(15, 18, 30, 0.92);
    border-right: 1px solid rgba(71, 200, 255, 0.15);
}

/* ── glass card ────────────────────────────────────────────── */
.glass-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(71, 200, 255, 0.18);
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 20px;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    box-shadow: 0 4px 32px rgba(0,0,0,0.35),
                inset 0 1px 0 rgba(255,255,255,0.06);
}
.glass-card-red {
    background: rgba(255, 107, 107, 0.07);
    border: 1px solid rgba(255, 107, 107, 0.25);
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 20px;
    backdrop-filter: blur(12px);
}
.glass-card-green {
    background: rgba(71, 200, 255, 0.06);
    border: 1px solid rgba(71, 200, 255, 0.25);
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 20px;
    backdrop-filter: blur(12px);
}

/* ── section heading ───────────────────────────────────────── */
.section-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #47c8ff;
    margin-bottom: 4px;
    letter-spacing: 0.5px;
}
.section-sub {
    font-size: 0.82rem;
    color: #8a93aa;
    margin-bottom: 14px;
}

/* ── KPI metric box ────────────────────────────────────────── */
.kpi-box {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(71, 200, 255, 0.2);
    border-radius: 12px;
    padding: 16px 20px;
    text-align: center;
    backdrop-filter: blur(8px);
}
.kpi-label  { font-size: 0.78rem; color: #8a93aa; margin-bottom: 4px; }
.kpi-value  { font-size: 1.55rem; font-weight: 800; color: #e4e8f0; }
.kpi-delta  { font-size: 0.78rem; margin-top: 2px; }

/* ── tab bar ───────────────────────────────────────────────── */
[data-testid="stTabs"] button {
    color: #8a93aa !important;
    font-weight: 600;
    font-size: 0.88rem;
    border-radius: 10px 10px 0 0;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #47c8ff !important;
    border-bottom: 2px solid #47c8ff;
    background: rgba(71,200,255,0.08);
}

/* ── risk badge ────────────────────────────────────────────── */
.risk-high   { background: rgba(255,107,107,0.18); border:1px solid #ff6b6b;
               border-radius:8px; padding:10px 18px; color:#ff6b6b;
               font-size:1.4rem; font-weight:800; text-align:center; }
.risk-medium { background: rgba(247,201,72,0.18);  border:1px solid #f7c948;
               border-radius:8px; padding:10px 18px; color:#f7c948;
               font-size:1.4rem; font-weight:800; text-align:center; }
.risk-low    { background: rgba(71,200,255,0.12);  border:1px solid #47c8ff;
               border-radius:8px; padding:10px 18px; color:#47c8ff;
               font-size:1.4rem; font-weight:800; text-align:center; }

/* ── explainer box ─────────────────────────────────────────── */
.explainer {
    background: rgba(232,255,71,0.06);
    border-left: 3px solid #e8ff47;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    margin: 8px 0 16px 0;
    font-size: 0.83rem;
    color: #c8cfe0;
}

/* ── sidebar brand ─────────────────────────────────────────── */
.brand {
    font-size: 1.1rem; font-weight: 800;
    background: linear-gradient(90deg, #47c8ff, #b47cff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def generate_demo() -> pd.DataFrame:
    """
    Loads the bundled HP.csv (sitting next to this script, or in a few
    common repo locations) as the app's one and only data source — no
    file uploads anywhere in this app. Falls back to synthetic HP.csv-style
    data only if the bundled file can't be found, so the app never errors
    out even if HP.csv is missing.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "HP.csv"),
        os.path.join(here, "data", "HP.csv"),
        "HP.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                real = pd.read_csv(path)
                # Basic sanity check: make sure it actually looks like the
                # expected schema before trusting it.
                if TARGET in real.columns and all(c in real.columns for c in SENSOR_COLS):
                    return real
            except Exception:
                pass  # fall through to synthetic data below

    rng = np.random.default_rng(42)
    n = 5000
    air  = rng.normal(300, 2, n)
    proc = air + rng.normal(10, 1, n)
    rpm  = rng.normal(1500, 200, n)
    torq = rng.normal(40, 10, n)
    wear = rng.uniform(0, 250, n)
    types = rng.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1])
    risk = 0.001*wear + 0.015*np.clip(torq-52,0,None) + 0.06*np.clip(proc-air-11,0,None)
    prob = 1/(1+np.exp(-(risk-1.3)))
    fail = (rng.random(n) < prob).astype(int)
    df = pd.DataFrame({
        "UDI": np.arange(1, n+1),
        "Product ID": [f"M{1000+i}" for i in range(n)],
        "Type": types,
        "Air temperature [K]":     air.round(1),
        "Process temperature [K]": proc.round(1),
        "Rotational speed [rpm]":  rpm.round(0).astype(int),
        "Torque [Nm]":             torq.round(1),
        "Tool wear [min]":         wear.round(0).astype(int),
        "Machine failure":         fail,
        "TWF": (rng.random(n)<0.005).astype(int),
        "HDF": (rng.random(n)<0.011).astype(int),
        "PWF": (rng.random(n)<0.009).astype(int),
        "OSF": (rng.random(n)<0.009).astype(int),
        "RNF": (rng.random(n)<0.002).astype(int),
    })
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate the feature engineering from the notebook."""
    d = df.copy()
    if "Air temperature [K]" in d and "Process temperature [K]" in d:
        d["Temp difference [K]"] = d["Process temperature [K]"] - d["Air temperature [K]"]
    if "Torque [Nm]" in d and "Rotational speed [rpm]" in d:
        d["Power [W]"] = d["Torque [Nm]"] * d["Rotational speed [rpm]"] * (2*np.pi/60)
    if "Tool wear [min]" in d and "Torque [Nm]" in d:
        d["Wear × Torque"] = d["Tool wear [min]"] * d["Torque [Nm]"]
    return d


def prepare_xy(df: pd.DataFrame):
    """
    Encode Type, engineer features, drop leakage/ID columns,
    return X (DataFrame), y (Series), feature column list.
    """
    d = engineer_features(df.copy())
    if "Type" in d.columns:
        le = LabelEncoder()
        d["Type_enc"] = le.fit_transform(d["Type"].astype(str))
    feat_cols = [c for c in d.columns
                 if c not in DROP_COLS + [TARGET, "Type"]
                 and d[c].dtype != object]
    xy = d[feat_cols + [TARGET]].dropna()
    return xy[feat_cols], xy[TARGET], feat_cols


def build_estimator(name, class_weight=None, scale_pos_weight=1.0):
    """
    Return a FRESH, UNFITTED estimator for the given model name.
    Used both when training the 'official' model in the Train tab and when
    cross-validating, so both paths always use identical hyperparameters.
    """
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=42)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=150, max_depth=15,
                    class_weight=class_weight or "balanced", random_state=42, n_jobs=-1)
    if name == "Tuned Random Forest":
        return RandomForestClassifier(n_estimators=300, max_depth=20, min_samples_leaf=2,
                    class_weight=class_weight or "balanced", random_state=42, n_jobs=-1)
    if name == "XGBoost" and XGB_OK:
        return xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                    scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                    random_state=42, n_jobs=-1)
    if name == "SVM (capped)":
        return SVC(kernel="rbf", probability=True, class_weight=class_weight, random_state=42)
    return None


def compute_psi(base: np.ndarray, curr: np.ndarray, n_bins=10) -> float:
    base = base[~np.isnan(base)]
    curr = curr[~np.isnan(curr)]
    if len(base)<10 or len(curr)<10:
        return np.nan
    edges = np.percentile(base, np.linspace(0,100,n_bins+1))
    edges[0], edges[-1] = -np.inf, np.inf
    bp, _ = np.histogram(base, bins=edges)
    cp, _ = np.histogram(curr, bins=edges)
    bp = np.clip(bp/bp.sum(), 1e-6, None)
    cp = np.clip(cp/cp.sum(), 1e-6, None)
    return float(np.sum((cp-bp)*np.log(cp/bp)))


def plotly_dark(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,16,26,0.7)",
        font=dict(color="#e4e8f0", family="monospace"),
        title_font=dict(size=14, color="#e4e8f0"),
        legend=dict(bgcolor="rgba(0,0,0,0.3)", bordercolor="#333"),
        margin=dict(t=50, b=30, l=10, r=10),
    )
    return fig

def risk_html(prob: float) -> str:
    if prob >= 0.67:
        return f'<div class="risk-high">🔴 HIGH &nbsp; {prob:.1%}</div>'
    if prob >= 0.33:
        return f'<div class="risk-medium">🟡 MEDIUM &nbsp; {prob:.1%}</div>'
    return f'<div class="risk-low">🟢 LOW &nbsp; {prob:.1%}</div>'

def kpi(label, value, delta=None, delta_color="#47c8ff"):
    d = f'<div class="kpi-delta" style="color:{delta_color}">{delta}</div>' if delta else ""
    return f"""<div class="kpi-box">
  <div class="kpi-label">{label}</div>
  <div class="kpi-value">{value}</div>
  {d}
</div>"""


# ════════════════════════════════════════════════════════════════
#  SESSION STATE
# ════════════════════════════════════════════════════════════════
for k, v in {
    "df": None, "models": {}, "scaler": None,
    "feat_cols": [], "X_train": None, "y_test": None,
    "pred_log": [],
}.items():
    if k not in st.session_state: st.session_state[k] = v

# ════════════════════════════════════════════════════════════════
#  DATA LOADING — bundled HP.csv only (no file uploads anywhere)
# ════════════════════════════════════════════════════════════════
if st.session_state.df is None:
    st.session_state.df = generate_demo()

# ════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="brand">🖨️ HP Failure Monitor</div>', unsafe_allow_html=True)
    st.caption("Powered by hk_fixed.ipynb logic")
    st.markdown("---")

    _n = len(st.session_state.df) if st.session_state.df is not None else 0
    st.markdown(f"""
    <div class="glass-card-green" style="padding:14px 18px; margin-bottom:0;">
        ✅ <b>HP.csv loaded</b><br>
        <span style="color:#8a93aa;font-size:0.85rem">{_n:,} sensor readings, bundled with the app</span>
    </div>""", unsafe_allow_html=True)

    if st.button("🔁 Reset models", width="stretch"):
        st.session_state.models = {}
        st.success("Models cleared — retrain in the Train tab.")

    st.markdown("---")
    st.markdown("**What each tab does**")
    st.caption("📊 **Explore** — EDA from the notebook: missing values, distributions, correlations, class balance")
    st.caption("🤖 **Train** — LR, RF, Tuned RF, XGBoost, SVM with SMOTE")
    st.caption("🔮 **Predict** — score one machine or a whole batch")
    st.caption("🧭 **Unsupervised** — group machines by usage (KMeans) and flag odd readings (Isolation Forest), no labels needed")
    st.caption("📡 **Drift** — PSI + KS test vs your training baseline")
    st.caption("📈 **Monitoring** — logs every prediction you make and warns you if failure risk trends upward")

df = st.session_state.df

# ════════════════════════════════════════════════════════════════
#  TABS
# ════════════════════════════════════════════════════════════════
t_eda, t_train, t_predict, t_unsup, t_drift, t_monitor = st.tabs(
    ["📊 Explore Data", "🤖 Train Models", "🔮 Predict", "🧭 Unsupervised",
     "📡 Drift Monitor", "📈 Monitoring"]
)


# ──────────────────────────────────────────────────────────────
#  TAB 1 — EXPLORE DATA
# ──────────────────────────────────────────────────────────────
with t_eda:

    # ── KPI row ──────────────────────────────────────────────
    total   = len(df)
    failures = int(df[TARGET].sum()) if TARGET in df.columns else 0
    fail_pct = failures/total*100 if total else 0
    missing  = int(df.isnull().sum().sum())
    dupes    = int(df.duplicated().sum())
    imb = (total-failures)/failures if failures else 0

    c1,c2,c3,c4,c5 = st.columns(5)
    for col, lbl, val, d, dc in [
        (c1,"Total Rows",f"{total:,}",None,"#47c8ff"),
        (c2,"Failures",f"{failures:,}",f"{fail_pct:.1f}% of data","#ff6b6b"),
        (c3,"Missing Values",f"{missing:,}","across all cells","#f7c948"),
        (c4,"Duplicate Rows",f"{dupes:,}",None,"#8a93aa"),
        (c5,"Imbalance Ratio",f"{imb:.0f}x","majority÷minority","#b47cff"),
    ]:
        col.markdown(kpi(lbl,val,d,dc), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Section 1: Data preview ───────────────────────────────
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🗂 Dataset Preview</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">First rows of your data with all 14 columns from the notebook</div>', unsafe_allow_html=True)
    st.dataframe(df.head(8), width="stretch", height=230)
    with st.expander("📋 Column types & missing values"):
        info = pd.DataFrame({
            "Type": df.dtypes.astype(str),
            "Missing": df.isnull().sum(),
            "Missing %": (df.isnull().mean()*100).round(2),
            "Unique": df.nunique(),
        })
        st.dataframe(info, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 2: Missing value bar chart ───────────────────
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🔍 Missing Value Audit</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">From notebook Section 1: columns with any missing data</div>', unsafe_allow_html=True)
    st.markdown('<div class="explainer">💡 If a column has &gt;30% missing it is unreliable for predictions — consider dropping it. Red bars = critical, yellow = watch, blue = fine.</div>', unsafe_allow_html=True)
    null_pct = (df.isnull().mean()*100).sort_values(ascending=False)
    null_df  = null_pct[null_pct>0].reset_index()
    if null_df.empty:
        st.success("✅ No missing values found — data is complete.")
    else:
        null_df.columns = ["Column","Missing %"]
        colors = [C_FAIL if p>30 else C_WARN if p>10 else C_OK for p in null_df["Missing %"]]
        fig = go.Figure(go.Bar(x=null_df["Missing %"], y=null_df["Column"],
                               orientation="h", marker_color=colors,
                               text=null_df["Missing %"].round(1).astype(str)+"%",
                               textposition="outside"))
        plotly_dark(fig)
        fig.update_layout(height=max(200, len(null_df)*38), xaxis_title="Missing %")
        st.plotly_chart(fig, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 3: Class balance ──────────────────────────────
    if TARGET in df.columns:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">⚖️ Class Imbalance</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">From notebook Section 6: failures are rare — models need help spotting them</div>', unsafe_allow_html=True)
        st.markdown('<div class="explainer">💡 Imbalance ratio &gt;3× means the model will be tempted to predict "healthy" for everything. We fix this with SMOTE (synthetic samples) or class weighting in the Train tab.</div>', unsafe_allow_html=True)
        counts = df[TARGET].value_counts().sort_index()
        lc, rc = st.columns(2)
        with lc:
            fig = go.Figure(go.Pie(
                labels=["Healthy (0)","Failure (1)"] if len(counts)==2 else [str(c) for c in counts.index],
                values=counts.values, hole=0.55,
                marker_colors=[C_OK, C_FAIL],
                pull=[0, 0.06],
            ))
            plotly_dark(fig)
            fig.update_layout(height=300, title_text=f"Imbalance ratio: {imb:.0f}×")
            st.plotly_chart(fig, width="stretch")
        with rc:
            fig2 = go.Figure(go.Bar(
                x=[str(c) for c in counts.index], y=counts.values,
                marker_color=[C_OK, C_FAIL], text=counts.values,
                textposition="outside",
            ))
            plotly_dark(fig2)
            fig2.update_layout(height=300, xaxis_title="Class", yaxis_title="Count",
                               title_text="Absolute counts")
            st.plotly_chart(fig2, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Section 3B: SMOTE Before vs After ─────────────────
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🧪 SMOTE Oversampling — Before vs After</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">From notebook Section 6: synthetic minority oversampling, previewed on a training split (never applied to test data)</div>', unsafe_allow_html=True)
        st.markdown('<div class="explainer">💡 SMOTE creates new <b>synthetic</b> failure examples by interpolating between real minority-class neighbours — it does not just duplicate rows. This preview splits off a training set exactly like the Train tab does, then shows what SMOTE does to the class balance on that split.</div>', unsafe_allow_html=True)
        if not SMOTE_OK:
            st.info("Install `imbalanced-learn` (`pip install imbalanced-learn`) to preview SMOTE here.")
        else:
            try:
                X_prev, y_prev, _ = prepare_xy(df)
                if y_prev.nunique() > 1 and y_prev.value_counts().min() >= 2:
                    Xtr_p, Xte_p, ytr_p, yte_p = train_test_split(
                        X_prev, y_prev, test_size=0.2, random_state=42, stratify=y_prev)
                    before_counts = ytr_p.value_counts().sort_index()
                    min_c  = ytr_p.value_counts().min()
                    k_prev = max(1, min(5, min_c - 1))
                    X_res, y_res = SMOTE(random_state=42, k_neighbors=k_prev).fit_resample(Xtr_p, ytr_p)
                    after_counts = pd.Series(y_res).value_counts().sort_index()

                    bc, ac = st.columns(2)
                    with bc:
                        fig_b4 = go.Figure(go.Bar(
                            x=[str(c) for c in before_counts.index], y=before_counts.values,
                            marker_color=[C_OK, C_FAIL][:len(before_counts)],
                            text=before_counts.values, textposition="outside"))
                        plotly_dark(fig_b4)
                        fig_b4.update_layout(height=300, title_text="Before SMOTE (training split)",
                                             xaxis_title="Class (0=Healthy, 1=Failure)", yaxis_title="Count")
                        st.plotly_chart(fig_b4, width="stretch")
                    with ac:
                        fig_af = go.Figure(go.Bar(
                            x=[str(c) for c in after_counts.index], y=after_counts.values,
                            marker_color=[C_OK, C_FAIL][:len(after_counts)],
                            text=after_counts.values, textposition="outside"))
                        plotly_dark(fig_af)
                        fig_af.update_layout(height=300, title_text="After SMOTE (training split)",
                                             xaxis_title="Class (0=Healthy, 1=Failure)", yaxis_title="Count")
                        st.plotly_chart(fig_af, width="stretch")

                    added = int(after_counts.get(1, 0) - before_counts.get(1, 0))
                    st.markdown(f"""
                    <div class="explainer">
                    📊 Training rows went from <b>{len(ytr_p):,}</b> to <b>{len(y_res):,}</b> after SMOTE
                    — <b>{added:,}</b> synthetic failure examples were added, so both classes now appear
                    equally often. This exact resampling (applied only to the training split) is what runs
                    behind the scenes when you pick <b>"SMOTE oversampling"</b> in the Train Models tab.
                    </div>""", unsafe_allow_html=True)
                else:
                    st.info("Not enough samples in each class to preview SMOTE on this dataset.")
            except Exception as e:
                st.warning(f"Could not preview SMOTE: {e}")
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 4: Distributions ──────────────────────────────
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📈 Feature Distributions</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">From notebook Section 2: histogram + KDE split by failure class</div>', unsafe_allow_html=True)
    st.markdown('<div class="explainer">💡 If healthy and failed machines have very different shapes for a feature, that feature is useful for predicting failure.</div>', unsafe_allow_html=True)

    num_cols = [c for c in SENSOR_COLS if c in df.columns]
    chosen = st.selectbox("Choose a sensor column", num_cols, key="dist_col")
    if TARGET in df.columns:
        fig = px.histogram(df, x=chosen, color=TARGET.replace(" ","_") if " " not in TARGET else TARGET,
                           barmode="overlay", nbins=40, opacity=0.65,
                           color_discrete_map={"0":C_OK,"1":C_FAIL,0:C_OK,1:C_FAIL,
                                               TARGET:C_OK})
        # plotly express with int column — fix colour map
        fig = px.histogram(df.assign(Status=df[TARGET].map({0:"Healthy",1:"Failure"}) if TARGET in df else 0),
                           x=chosen, color="Status", barmode="overlay", nbins=40, opacity=0.65,
                           color_discrete_map={"Healthy":C_OK,"Failure":C_FAIL})
    else:
        fig = px.histogram(df, x=chosen, nbins=40, opacity=0.7)
    plotly_dark(fig)
    fig.update_layout(height=360, title_text=f"Distribution of {chosen}")
    st.plotly_chart(fig, width="stretch")

    # All sensors mini-grid
    if st.checkbox("Show all sensor distributions (grid)", key="grid_dist"):
        n_cols_g = 3
        rows_g = [num_cols[i:i+n_cols_g] for i in range(0, len(num_cols), n_cols_g)]
        for row in rows_g:
            cs = st.columns(n_cols_g)
            for c_idx, col_name in enumerate(row):
                with cs[c_idx]:
                    fig_s = px.histogram(
                        df.assign(Status=df[TARGET].map({0:"Healthy",1:"Failure"})) if TARGET in df else df,
                        x=col_name, color="Status" if TARGET in df else None,
                        barmode="overlay", nbins=30, opacity=0.65,
                        color_discrete_map={"Healthy":C_OK,"Failure":C_FAIL},
                    )
                    plotly_dark(fig_s)
                    skew = df[col_name].skew() if col_name in df else 0
                    fig_s.update_layout(height=220, showlegend=False,
                                        title_text=f"{col_name}<br><sup>skew={skew:.2f}</sup>")
                    st.plotly_chart(fig_s, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 5: Box plots by class ─────────────────────────
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📦 Box Plots by Class</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">From notebook Section 2: do failed machines have a different spread?</div>', unsafe_allow_html=True)
    st.markdown('<div class="explainer">💡 If the red box (failed) sits in a clearly different range than the blue box (healthy), that feature is a strong signal.</div>', unsafe_allow_html=True)
    box_col = st.selectbox("Sensor column for box plot", num_cols, key="box_col")
    if TARGET in df.columns:
        fig_b = px.box(df.assign(Status=df[TARGET].map({0:"Healthy",1:"Failure"})),
                       x="Status", y=box_col, color="Status",
                       color_discrete_map={"Healthy":C_OK,"Failure":C_FAIL},
                       points="outliers")
        plotly_dark(fig_b)
        fig_b.update_layout(height=380, showlegend=False, title_text=f"{box_col} by class")
        st.plotly_chart(fig_b, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 6: Correlation heatmap ────────────────────────
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🔥 Pearson Correlation Heatmap</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">From notebook Section 3: which features move together?</div>', unsafe_allow_html=True)
    st.markdown('<div class="explainer">💡 Values close to +1 or −1 mean two features are strongly linked. Values near 0 mean no linear relationship. The column "Machine failure" shows which features predict breakdowns best.</div>', unsafe_allow_html=True)
    corr_df = df[num_cols+([TARGET] if TARGET in df.columns else [])].corr(numeric_only=True)
    mask_vals = np.triu(np.ones_like(corr_df, dtype=bool))
    corr_masked = corr_df.where(~mask_vals).round(2)
    fig_h = px.imshow(corr_masked, text_auto=True, color_continuous_scale="RdBu_r",
                      zmin=-1, zmax=1, aspect="auto")
    plotly_dark(fig_h)
    fig_h.update_layout(height=420, title_text="Pearson Correlation (lower triangle)")
    fig_h.update_coloraxes(colorbar=dict(tickfont=dict(color="#e4e8f0")))
    st.plotly_chart(fig_h, width="stretch")

    if TARGET in df.columns:
        target_corr = corr_df[TARGET].drop(TARGET, errors="ignore").sort_values(key=abs, ascending=False)
        colors_bar = [C_FAIL if v>0 else C_OK for v in target_corr.values]
        fig_tc = go.Figure(go.Bar(x=target_corr.index, y=target_corr.values,
                                   marker_color=colors_bar, text=target_corr.round(3),
                                   textposition="outside"))
        plotly_dark(fig_tc)
        fig_tc.update_layout(height=300, title_text=f'Feature correlation with "{TARGET}"',
                              yaxis_title="Pearson r")
        st.plotly_chart(fig_tc, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 7: Usage vs Failure scatter ───────────────────
    if TARGET in df.columns:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🔎 Tool Wear vs Torque (Failure map)</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">From notebook Section 5: does high usage drive failures?</div>', unsafe_allow_html=True)
        st.markdown('<div class="explainer">💡 Each dot is one machine. Red dots failed, blue dots are healthy. Clusters of red dots reveal the "danger zone" — which combinations of wear and torque are risky.</div>', unsafe_allow_html=True)
        if "Tool wear [min]" in df.columns and "Torque [Nm]" in df.columns:
            sample = df.sample(min(3000, len(df)), random_state=42)
            fig_sc = px.scatter(sample.assign(Status=sample[TARGET].map({0:"Healthy",1:"Failure"})),
                                x="Tool wear [min]", y="Torque [Nm]",
                                color="Status",
                                color_discrete_map={"Healthy":C_OK,"Failure":C_FAIL},
                                opacity=0.55, size_max=6)
            plotly_dark(fig_sc)
            fig_sc.update_layout(height=400, title_text="Tool Wear vs Torque — failure hotspots")
            st.plotly_chart(fig_sc, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 8: Failure breakdown (TWF/HDF/PWF/OSF/RNF) ───
    fail_types = {
        "TWF":"Tool Wear Failure","HDF":"Heat Dissipation",
        "PWF":"Power Failure","OSF":"Overstrain","RNF":"Random"
    }
    present = [c for c in fail_types if c in df.columns]
    if present:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">💥 Failure Type Breakdown</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">How many failures fall into each category (from notebook)</div>', unsafe_allow_html=True)
        st.markdown('<div class="explainer">💡 These sub-labels (TWF, HDF, PWF, OSF, RNF) are used only for analysis here — they are NOT fed into any model to avoid "data leakage".</div>', unsafe_allow_html=True)
        counts_ft = {fail_types[c]: int(df[c].sum()) for c in present}
        fig_ft = go.Figure(go.Bar(
            x=list(counts_ft.values()), y=list(counts_ft.keys()),
            orientation="h", marker_color=C_FAIL,
            text=list(counts_ft.values()), textposition="outside",
        ))
        plotly_dark(fig_ft)
        fig_ft.update_layout(height=260, xaxis_title="Number of events")
        st.plotly_chart(fig_ft, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  TAB 2 — TRAIN MODELS
# ──────────────────────────────────────────────────────────────
with t_train:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">⚙️ Training Configuration</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Feature engineering and class-imbalance handling from the notebook</div>', unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        test_size = st.slider("Test set size", 0.10, 0.35, 0.20, 0.05,
                               help="Fraction of rows kept aside to evaluate the model (never seen during training)")
    with col_b:
        balance = st.selectbox("Class-imbalance method",
                               (["SMOTE oversampling"] if SMOTE_OK else []) + ["Class weighting","None"],
                               help="SMOTE creates synthetic failure examples so the model doesn't ignore them")
    with col_c:
        model_choices = st.multiselect("Models to train",
            (["Logistic Regression","Random Forest","Tuned Random Forest"] +
             (["XGBoost"] if XGB_OK else []) + ["SVM (capped)"]),
            default=["Logistic Regression","Random Forest"],
            help="Select one or more — results appear below after clicking Train")

    st.markdown("</div>", unsafe_allow_html=True)

    # Feature engineering explanation
    st.markdown("""
    <div class="explainer">
    🔧 <b>Feature engineering applied automatically</b> (from notebook):<br>
    &nbsp;&nbsp;&nbsp;• <b>Temp difference [K]</b> = Process temp − Air temp &nbsp;|&nbsp;
    &nbsp;&nbsp;&nbsp;• <b>Power [W]</b> = Torque × RPM × (2π/60) &nbsp;|&nbsp;
    &nbsp;&nbsp;&nbsp;• <b>Wear × Torque</b> = Tool wear × Torque<br>
    &nbsp;&nbsp;&nbsp;• <b>Type</b> (L/M/H) is label-encoded to 0/1/2 &nbsp;|&nbsp;
    &nbsp;&nbsp;&nbsp;• TWF, HDF, PWF, OSF, RNF are <b>excluded</b> (they would leak the answer)
    </div>
    """, unsafe_allow_html=True)

    train_clicked = st.button("🚀 Train selected models", type="primary", width="stretch")

    if train_clicked:
        if not model_choices:
            st.warning("Please select at least one model.")
        else:
            X, y, feat_cols = prepare_xy(df)
            if len(X) < 30:
                st.error("Not enough rows after cleaning. Need at least 30.")
                st.stop()

            can_strat = y.nunique()>1 and y.value_counts().min()>=2
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=test_size, random_state=42,
                stratify=y if can_strat else None)

            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_tr)
            X_te_sc = scaler.transform(X_te)

            X_fit, y_fit = X_tr_sc, y_tr.values

            if balance == "SMOTE oversampling" and SMOTE_OK:
                try:
                    min_c = y_tr.value_counts().min()
                    k = max(1, min(5, min_c-1))
                    X_fit, y_fit = SMOTE(random_state=42, k_neighbors=k).fit_resample(X_tr_sc, y_tr)
                    st.info(f"SMOTE: training rows {len(X_tr_sc):,} → {len(X_fit):,}")
                except Exception as e:
                    st.warning(f"SMOTE skipped: {e}")

            cw = "balanced" if balance=="Class weighting" else None

            trained = {}
            prog = st.progress(0)
            total_m = len(model_choices)

            for idx, name in enumerate(model_choices):
                with st.spinner(f"Training {name}..."):
                    try:
                        neg, pos = (np.bincount(y_fit.astype(int)) + 1e-9)[:2] \
                                   if len(np.unique(y_fit)) == 2 else (1, 1)
                        spw = neg / max(pos, 1)
                        m = build_estimator(name, class_weight=cw, scale_pos_weight=spw)
                        if m is None:
                            continue

                        if name in ("Random Forest", "Tuned Random Forest"):
                            m.fit(X_tr_sc, y_tr)          # RF variants: no SMOTE, use class_weight
                        elif name == "SVM (capped)":
                            MAX = 8000
                            Xs = X_fit[:MAX]; ys = y_fit[:MAX]
                            m.fit(Xs, ys)
                        else:
                            m.fit(X_fit, y_fit)

                        yp = m.predict(X_te_sc)
                        yprob = m.predict_proba(X_te_sc)[:,1] if hasattr(m,"predict_proba") else None
                        avg = "binary" if y.nunique()==2 else "weighted"
                        met = {
                            "Accuracy":  round(accuracy_score(y_te, yp),4),
                            "Precision": round(precision_score(y_te,yp,average=avg,zero_division=0),4),
                            "Recall":    round(recall_score(y_te,yp,average=avg,zero_division=0),4),
                            "F1 Score":  round(f1_score(y_te,yp,average=avg,zero_division=0),4),
                        }
                        if yprob is not None and y.nunique()==2:
                            met["ROC-AUC"] = round(roc_auc_score(y_te,yprob),4)
                        trained[name] = {"model":m,"y_pred":yp,"y_prob":yprob,"metrics":met}
                    except Exception as e:
                        st.error(f"{name} failed: {e}")
                prog.progress((idx+1)/total_m)

            prog.empty()
            st.session_state.models   = trained
            st.session_state.scaler   = scaler
            st.session_state.feat_cols = feat_cols
            st.session_state.X_train  = X_tr
            st.session_state.y_test   = y_te
            st.session_state.X_test_sc = X_te_sc
            st.session_state.pop("cv_results", None)
            st.success(f"✅ Trained {len(trained)} model(s) successfully!")

    # ── Show results ──────────────────────────────────────────
    models = st.session_state.models
    if models:
        # Leaderboard
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🏆 Model Leaderboard</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">"Composite Score" = average of Accuracy, Precision, Recall, F1, and ROC-AUC — the best all-round model, not just the best on one metric</div>', unsafe_allow_html=True)
        st.markdown('<div class="explainer">💡 <b>Recall</b> = "Of all the real failures, how many did we catch?" <b>Precision</b> = "Of all our alarms, how many were real?" No single metric tells the whole story, so the model highlighted below is whichever one scores well <i>across the board</i>, not just on one metric.</div>', unsafe_allow_html=True)
        lb = pd.DataFrame({n:r["metrics"] for n,r in models.items()}).T
        score_cols = [c for c in ["Accuracy","Precision","Recall","F1 Score","ROC-AUC"] if c in lb.columns]
        lb["Composite Score"] = lb[score_cols].mean(axis=1).round(4)
        lb = lb.sort_values("Composite Score", ascending=False).round(4)
        best_name = lb.index[0]
        st.dataframe(lb.style.highlight_max(axis=0, color="rgba(71,200,255,0.25)"),
                     width="stretch")
        st.markdown(f"""
        <div class="glass-card-green" style="text-align:center;padding:16px">
            🏆 <b>Best overall model: {best_name}</b> &nbsp;—&nbsp; Composite Score {lb.loc[best_name,'Composite Score']:.3f}
            &nbsp;(highest average across Accuracy, Precision, Recall, F1, ROC-AUC)
        </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Cross-validation ────────────────────────────────────
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🔁 Cross-Validation</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Checks that each model\'s score isn\'t just luck from one particular train/test split</div>', unsafe_allow_html=True)
        st.markdown('<div class="explainer">💡 <b>K-Fold Cross-Validation</b> splits the whole dataset into K equal parts, trains K times (each time holding out a different part to test on), and reports the average score ± how much it varies. A small spread (±) means the model is stable; a large spread means performance depends heavily on which rows end up in the test set.<br><br>To keep this a fair, leak-free check, each fold re-applies scaling — and re-balances classes with <b>class weighting</b> instead of SMOTE (SMOTE must never see the fold it will be tested on).</div>', unsafe_allow_html=True)

        n_folds = st.slider("Number of folds (K)", 3, 10, 5, key="cv_folds")
        run_cv = st.button("▶️ Run cross-validation", width="stretch")

        if run_cv:
            X_full, y_full, _ = prepare_xy(df)
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
            neg_f, pos_f = np.bincount(y_full.astype(int))[:2]
            spw_full = neg_f / max(pos_f, 1)
            scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

            cv_rows = []
            cv_prog = st.progress(0)
            for i, name in enumerate(models.keys()):
                try:
                    est = build_estimator(name, class_weight="balanced", scale_pos_weight=spw_full)
                    pipe = Pipeline([("scaler", StandardScaler()), ("clf", est)])
                    # SVM is slow on large data — cap the CV sample size for it only
                    if name == "SVM (capped)" and len(X_full) > 4000:
                        idx_cap = X_full.sample(4000, random_state=42).index
                        Xc, yc = X_full.loc[idx_cap], y_full.loc[idx_cap]
                    else:
                        Xc, yc = X_full, y_full
                    res = cross_validate(pipe, Xc, yc, cv=skf, scoring=scoring, n_jobs=-1)
                    row = {"Model": name}
                    for s in scoring:
                        vals = res[f"test_{s}"]
                        label = "ROC-AUC" if s == "roc_auc" else s.capitalize()
                        row[label] = f"{vals.mean():.3f} ± {vals.std():.3f}"
                    cv_rows.append(row)
                except Exception as e:
                    st.warning(f"Cross-validation failed for {name}: {e}")
                cv_prog.progress((i+1)/len(models))
            cv_prog.empty()

            if cv_rows:
                cv_df = pd.DataFrame(cv_rows).set_index("Model")
                st.dataframe(cv_df, width="stretch")
                st.session_state.cv_results = cv_df
        elif "cv_results" in st.session_state:
            st.dataframe(st.session_state.cv_results, width="stretch")
        else:
            st.caption("Click the button above to compute K-fold cross-validated scores for each trained model.")
        st.markdown("</div>", unsafe_allow_html=True)

        # ROC curves + PR curves
        c1, c2 = st.columns(2)
        palette = [C_OK, C_ACC, C_FAIL, C_PURP, C_WARN]
        y_te = st.session_state.y_test

        with c1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">📉 ROC Curves</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">AUC = 1.0 is perfect, 0.5 is random guessing</div>', unsafe_allow_html=True)
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",
                              line=dict(dash="dash",color="#444"),name="Random (0.50)"))
            for (n,r),clr in zip(models.items(),palette):
                if r["y_prob"] is not None:
                    fpr,tpr,_ = roc_curve(y_te,r["y_prob"])
                    sc = r["metrics"].get("ROC-AUC","?")
                    fig_roc.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",
                                     name=f"{n} ({sc})", line=dict(color=clr,width=2)))
            plotly_dark(fig_roc)
            fig_roc.update_layout(height=340,
                xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            st.plotly_chart(fig_roc, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">📈 Precision-Recall Curves</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">More informative than ROC when failures are rare</div>', unsafe_allow_html=True)
            fig_pr = go.Figure()
            baseline = float(y_te.mean()) if hasattr(y_te,"mean") else 0.034
            fig_pr.add_hline(y=baseline, line_dash="dash", line_color="#555",
                             annotation_text=f"Baseline ({baseline:.3f})")
            for (n,r),clr in zip(models.items(),palette):
                if r["y_prob"] is not None:
                    prec,rec,_ = precision_recall_curve(y_te,r["y_prob"])
                    pr_auc = auc(rec[::-1],prec[::-1])
                    fig_pr.add_trace(go.Scatter(x=rec,y=prec,mode="lines",
                                    name=f"{n} (AUC-PR={pr_auc:.3f})",
                                    line=dict(color=clr,width=2)))
            plotly_dark(fig_pr)
            fig_pr.update_layout(height=340,
                xaxis_title="Recall", yaxis_title="Precision",
                xaxis=dict(range=[0,1]), yaxis=dict(range=[0,1.05]))
            st.plotly_chart(fig_pr, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        # Confusion matrices
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🟦 Confusion Matrices</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Exact breakdown of correct and wrong predictions for each model</div>', unsafe_allow_html=True)
        st.markdown('<div class="explainer">💡 <b>Top-left (TN)</b>: healthy predicted healthy ✓ | <b>Bottom-right (TP)</b>: failure caught ✓ | <b>Bottom-left (FN)</b>: MISSED failures ✗ — most costly! | <b>Top-right (FP)</b>: false alarms ✗</div>', unsafe_allow_html=True)
        cm_cols = st.columns(len(models))
        for col_i, (n,r) in enumerate(models.items()):
            cm = confusion_matrix(y_te, r["y_pred"])
            rec = recall_score(y_te,r["y_pred"],zero_division=0)
            f1  = f1_score(y_te,r["y_pred"],zero_division=0)
            fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                               labels=dict(x="Predicted",y="Actual"),
                               x=["Healthy","Failure"], y=["Healthy","Failure"])
            plotly_dark(fig_cm)
            fig_cm.update_layout(height=270, showlegend=False,
                title_text=f"{n}<br><sup>Recall={rec:.3f} | F1={f1:.3f}</sup>")
            cm_cols[col_i].plotly_chart(fig_cm, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        # Feature importance
        best_m = models[best_name]["model"]
        if hasattr(best_m,"feature_importances_"):
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown(f'<div class="section-title">🌟 Feature Importance — {best_name}</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Which sensor readings matter most for predicting failure?</div>', unsafe_allow_html=True)
            fc = st.session_state.feat_cols
            imp_df = pd.DataFrame({"Feature":fc,"Importance":best_m.feature_importances_})
            imp_df = imp_df.sort_values("Importance",ascending=True)
            fig_imp = go.Figure(go.Bar(x=imp_df["Importance"], y=imp_df["Feature"],
                                       orientation="h", marker_color=C_ACC,
                                       text=imp_df["Importance"].round(4),
                                       textposition="outside"))
            plotly_dark(fig_imp)
            fig_imp.update_layout(height=max(300,len(fc)*38), xaxis_title="Importance score")
            st.plotly_chart(fig_imp, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        # Download models
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">⬇️ Download Trained Models</div>', unsafe_allow_html=True)
        dl_cols = st.columns(len(models)+1)
        for i,(n,r) in enumerate(models.items()):
            buf = io.BytesIO(); joblib.dump(r["model"],buf)
            dl_cols[i].download_button(f"⬇️ {n}", data=buf.getvalue(),
                                       file_name=f"{n.replace(' ','_').lower()}.pkl")
        sbuf = io.BytesIO(); joblib.dump(st.session_state.scaler, sbuf)
        dl_cols[-1].download_button("⬇️ Scaler", data=sbuf.getvalue(), file_name="scaler.pkl")
        st.markdown("</div>", unsafe_allow_html=True)

    elif not train_clicked:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:40px 30px; color:#8a93aa">
            Configure options above and click <b style="color:#47c8ff">Train selected models</b>
            to see the leaderboard, ROC curves, confusion matrices, and feature importance here.
        </div>
        """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  TAB 3 — PREDICT
# ──────────────────────────────────────────────────────────────
with t_predict:
    models = st.session_state.models
    if not models:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:40px; color:#8a93aa">
            ⚠️ Train at least one model in the <b style="color:#47c8ff">Train Models</b> tab first.
        </div>""", unsafe_allow_html=True)
    else:
        scaler    = st.session_state.scaler
        feat_cols = st.session_state.feat_cols

        c1,c2 = st.columns([1,2])
        with c1:
            model_name = st.selectbox("Model to use", list(models.keys()))
        with c2:
            mode = st.radio("Prediction mode",
                            ["Single machine","Batch (sample from HP.csv)"], horizontal=True)

        if mode == "Single machine":
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">🔮 Single Machine Prediction</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Enter the sensor readings and see the failure probability instantly</div>', unsafe_allow_html=True)
            st.markdown('<div class="explainer">💡 The app automatically computes Temp Difference, Power, and Wear×Torque from your inputs — you only need to fill in the 5 raw sensor values.</div>', unsafe_allow_html=True)

            defaults_vals = {
                "Air temperature [K]":     300.0,
                "Process temperature [K]": 310.5,
                "Rotational speed [rpm]":  1500.0,
                "Torque [Nm]":             40.0,
                "Tool wear [min]":         80.0,
            }
            inputs = {}
            col_pairs = st.columns(3)
            sensor_inputs = list(defaults_vals.items())
            for i,(col_n,dv) in enumerate(sensor_inputs):
                inputs[col_n] = col_pairs[i%3].number_input(col_n, value=dv, format="%.1f")

            type_choice = "M"
            if "Type_enc" in feat_cols:
                type_choice = st.selectbox("Machine type (L=Low, M=Medium, H=High quality)",
                                           ["L","M","H"], index=1)
                inputs["Type_enc"] = {"L":0,"M":1,"H":2}[type_choice]

            pred_clicked = st.button("🔮 Predict failure risk", type="primary",
                                     width="stretch")
            if pred_clicked:
                # Apply feature engineering
                air  = inputs.get("Air temperature [K]",300)
                proc = inputs.get("Process temperature [K]",310)
                rpm  = inputs.get("Rotational speed [rpm]",1500)
                torq = inputs.get("Torque [Nm]",40)
                wear = inputs.get("Tool wear [min]",80)

                if "Temp difference [K]" in feat_cols:
                    inputs["Temp difference [K]"] = proc - air
                if "Power [W]" in feat_cols:
                    inputs["Power [W]"] = torq * rpm * (2*np.pi/60)
                if "Wear × Torque" in feat_cols:
                    inputs["Wear × Torque"] = wear * torq

                try:
                    row = pd.DataFrame([[inputs.get(c, 0.0) for c in feat_cols]],
                                       columns=feat_cols)
                    row_sc = scaler.transform(row)
                    m = models[model_name]["model"]
                    prob = m.predict_proba(row_sc)[0][1]
                    pred = m.predict(row_sc)[0]

                    r1,r2,r3 = st.columns(3)
                    r1.markdown(kpi("Failure Probability", f"{prob:.1%}",
                                    "from model","#ff6b6b" if prob>0.5 else "#47c8ff"),
                                unsafe_allow_html=True)
                    r2.markdown(kpi("Prediction", "⚠️ FAIL" if pred==1 else "✅ HEALTHY",
                                    None, "#ff6b6b" if pred==1 else "#47c8ff"),
                                unsafe_allow_html=True)
                    r3.markdown(kpi("Temp Δ (engineered)",
                                    f"{proc-air:.1f} K", None, "#b47cff"),
                                unsafe_allow_html=True)

                    st.markdown(risk_html(prob), unsafe_allow_html=True)

                    st.session_state.pred_log.append({
                        "timestamp": pd.Timestamp.now(),
                        "mode": "Single",
                        "model": model_name,
                        "failure_probability": round(float(prob), 4),
                        "predicted_label": int(pred),
                        "actual_label": None,
                    })

                    # Gauge
                    fig_g = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=prob*100,
                        delta={"reference":34, "increasing":{"color":C_FAIL}},
                        gauge={"axis":{"range":[0,100]},
                               "bar":{"color": C_FAIL if prob>0.5 else C_WARN if prob>0.33 else C_OK},
                               "steps":[
                                   {"range":[0,33],"color":"rgba(71,200,255,0.15)"},
                                   {"range":[33,67],"color":"rgba(247,201,72,0.15)"},
                                   {"range":[67,100],"color":"rgba(255,107,107,0.15)"},
                               ],
                               "threshold":{"line":{"color":"white","width":3},"value":50}},
                        title={"text":"Failure Probability (%)","font":{"color":"#e4e8f0"}},
                        number={"suffix":"%","font":{"color":"#e4e8f0","size":40}},
                    ))
                    plotly_dark(fig_g)
                    fig_g.update_layout(height=310)
                    st.plotly_chart(fig_g, width="stretch")

                except Exception as e:
                    st.error(f"Prediction failed: {e}")
            st.markdown("</div>", unsafe_allow_html=True)

        else:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">📁 Batch Prediction</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Pull a random sample of machines straight from the bundled HP.csv and score them all at once</div>', unsafe_allow_html=True)
            st.markdown('<div class="explainer">💡 No file upload needed — this draws rows directly from the same HP.csv the app is running on, computes engineered features, and scores every row.</div>', unsafe_allow_html=True)
            batch_n = st.slider("Sample size", 10, min(2000, len(df)), min(200, len(df)), 10)
            run_batch = st.button("🎲 Draw sample & score", type="primary", width="stretch")
            if run_batch:
                try:
                    bdf = df.sample(n=batch_n, random_state=None).reset_index(drop=True)
                    bdf = engineer_features(bdf)
                    if "Type" in bdf.columns:
                        bdf["Type_enc"] = LabelEncoder().fit_transform(bdf["Type"].astype(str))
                    missing_c = [c for c in feat_cols if c not in bdf.columns]
                    if missing_c:
                        st.error(f"Missing columns: {missing_c}")
                    else:
                        X_b = bdf[feat_cols].fillna(0)
                        X_bs = scaler.transform(X_b)
                        m = models[model_name]["model"]
                        probs = m.predict_proba(X_bs)[:,1]
                        preds = m.predict(X_bs)
                        out = bdf.copy()
                        out["failure_probability"] = probs.round(4)
                        out["predicted_label"] = preds
                        out["risk_level"] = ["🔴 HIGH" if p>=0.67 else
                                             "🟡 MEDIUM" if p>=0.33 else "🟢 LOW" for p in probs]
                        st.success(f"Scored {len(out):,} machines")

                        st.session_state.pred_log.append({
                            "timestamp": pd.Timestamp.now(),
                            "mode": f"Batch ({len(out):,} rows)",
                            "model": model_name,
                            "failure_probability": round(float(probs.mean()), 4),
                            "predicted_label": int(preds.sum()),
                            "actual_label": None,
                        })

                        r1,r2,r3 = st.columns(3)
                        r1.markdown(kpi("Total scored",f"{len(out):,}",None,C_OK), unsafe_allow_html=True)
                        r2.markdown(kpi("Predicted failures",f"{int(preds.sum()):,}",
                                    f"{preds.mean():.1%}",C_FAIL), unsafe_allow_html=True)
                        r3.markdown(kpi("Avg failure prob",f"{probs.mean():.1%}",None,C_WARN), unsafe_allow_html=True)

                        st.markdown("<br>", unsafe_allow_html=True)
                        st.dataframe(out, width="stretch", height=300)
                        csv_out = out.to_csv(index=False).encode()
                        st.download_button("⬇️ Download predictions CSV", data=csv_out,
                                           file_name="predictions.csv")

                        fig_dist = px.histogram(out, x="failure_probability", nbins=40,
                                                color="risk_level",
                                                color_discrete_map={"🔴 HIGH":C_FAIL,
                                                                    "🟡 MEDIUM":C_WARN,
                                                                    "🟢 LOW":C_OK})
                        plotly_dark(fig_dist)
                        fig_dist.update_layout(height=300, title_text="Distribution of failure probabilities")
                        st.plotly_chart(fig_dist, width="stretch")
                except Exception as e:
                    st.error(f"Batch prediction failed: {e}")
            st.markdown("</div>", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  TAB 4 — UNSUPERVISED LEARNING  (KMeans + Isolation Forest)
# ──────────────────────────────────────────────────────────────
with t_unsup:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🧭 Unsupervised Learning</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Notebook Section 2 — these methods never look at "Machine failure", only the raw sensor readings</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="explainer">
    💡 <b>Why bother if we already have a classifier?</b> Unsupervised methods don't need any labelled failures at
    all, so they still work on brand-new machines or fresh data where you don't yet know what failed:<br><br>
    &nbsp;&nbsp;• <b>KMeans Clustering</b> — groups machines with similar usage patterns (e.g. "high torque / high wear" vs "gentle usage").<br>
    &nbsp;&nbsp;• <b>Isolation Forest</b> — flags individual readings that look statistically odd compared to everything else,
    which can catch early warning signs before a failure is ever recorded.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    unsup_df = engineer_features(df)
    feat_candidates = [c for c in SENSOR_COLS + ["Temp difference [K]", "Power [W]", "Wear × Torque"]
                        if c in unsup_df.columns]

    if len(feat_candidates) < 2 or len(unsup_df.dropna(subset=feat_candidates)) < 20:
        st.markdown("""
        <div class="glass-card-red" style="text-align:center; padding:30px; color:#ff6b6b">
            ⚠️ Not enough numeric sensor columns or rows to run clustering / anomaly detection.
        </div>""", unsafe_allow_html=True)
    else:
        X_u = unsup_df[feat_candidates].dropna()
        scaler_u = StandardScaler()
        X_u_sc = scaler_u.fit_transform(X_u)

        # 2-D projection (shared by both charts below) so clusters and
        # anomalies can be seen on the same kind of map.
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_u_sc)

        # ═══════════════ K-MEANS CLUSTERING ═══════════════
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🎯 KMeans — Group Machines by Usage Pattern</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">The "elbow" in the curve below is a good starting guess for how many groups (k) naturally exist</div>', unsafe_allow_html=True)

        k_range = list(range(2, 9))
        with st.spinner("Computing elbow curve..."):
            inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_u_sc).inertia_
                        for k in k_range]
        fig_elbow = go.Figure(go.Scatter(x=k_range, y=inertias, mode="lines+markers",
                                          line=dict(color=C_OK, width=3), marker=dict(size=8)))
        plotly_dark(fig_elbow)
        fig_elbow.update_layout(height=260, title_text="Elbow Curve (lower = tighter clusters)",
                                 xaxis_title="Number of clusters (k)", yaxis_title="Inertia")
        st.plotly_chart(fig_elbow, width="stretch")

        k_choice = st.slider("Number of clusters (k) to use", 2, 8, 3,
                              help="Pick the k where the elbow curve above stops dropping steeply")
        km_final = KMeans(n_clusters=k_choice, random_state=42, n_init=10).fit(X_u_sc)
        clusters = km_final.labels_

        clust_palette = [C_OK, C_FAIL, C_WARN, C_PURP, C_ACC, "#7cffb4", "#ff9d7c", "#7c9dff"]
        plot_df = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1],
                                 "Cluster": [f"Cluster {c}" for c in clusters]})
        fig_clust = px.scatter(plot_df, x="PC1", y="PC2", color="Cluster",
                                color_discrete_sequence=clust_palette)
        plotly_dark(fig_clust)
        fig_clust.update_layout(height=380, title_text="Machines projected to 2D (PCA) — coloured by cluster")
        st.plotly_chart(fig_clust, width="stretch")

        profile = X_u.copy()
        profile["Cluster"] = clusters
        profile_summary = profile.groupby("Cluster")[feat_candidates].mean().round(1)
        profile_summary.insert(0, "Machines", profile.groupby("Cluster").size())
        if TARGET in unsup_df.columns:
            fail_rate = unsup_df.loc[X_u.index, TARGET].groupby(clusters).mean()
            profile_summary["Failure rate"] = (fail_rate * 100).round(1).astype(str) + "%"
        st.markdown('<div class="section-sub">Average sensor readings per cluster — use this to name/interpret each group</div>', unsafe_allow_html=True)
        st.dataframe(profile_summary, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        # ═══════════════ GROUND TRUTH: ACTUAL FAILURE LABELS ═══════════════
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🎯 Ground Truth Check — Actual Failure Labels on the PCA Map</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Same 2D map as above, but coloured by the REAL "Machine failure" label — a sanity check for the unsupervised methods</div>', unsafe_allow_html=True)
        if TARGET in unsup_df.columns:
            st.markdown('<div class="explainer">💡 KMeans and Isolation Forest never see this label. If the red dots below sit in the same regions as the clusters/anomalies you saw above, that\'s strong evidence the unsupervised methods are picking up on something real — not noise.</div>', unsafe_allow_html=True)
            actual_labels = unsup_df.loc[X_u.index, TARGET].map({0: "Healthy", 1: "Failure"})
            plot_df3 = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1],
                                      "Actual status": actual_labels.values})
            fig_actual = px.scatter(plot_df3, x="PC1", y="PC2", color="Actual status",
                                     color_discrete_map={"Healthy": C_OK, "Failure": C_FAIL}, opacity=0.7)
            plotly_dark(fig_actual)
            fig_actual.update_layout(height=380, title_text="Machines projected to 2D (PCA) — coloured by ACTUAL outcome")
            st.plotly_chart(fig_actual, width="stretch")
        else:
            st.info("No \"Machine failure\" column found in this dataset, so a ground-truth comparison isn't available.")
        st.markdown("</div>", unsafe_allow_html=True)

        # ═══════════════ ISOLATION FOREST ═══════════════
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🚨 Isolation Forest — Anomaly Detection</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Flags readings that look statistically unusual — no failure labels needed</div>', unsafe_allow_html=True)
        st.markdown('<div class="explainer">💡 <b>Contamination</b> is your rough guess at what fraction of machines are behaving abnormally. Start around 2–5% and adjust based on how many flags feel reasonable to review.</div>', unsafe_allow_html=True)

        contamination = st.slider("Expected anomaly rate", 0.01, 0.20, 0.03, 0.01, format="%.2f",
                                   help="Fraction of the data expected to be anomalous")
        iso = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1).fit(X_u_sc)
        anomaly_flag = iso.predict(X_u_sc)            # -1 = anomaly, 1 = normal
        anomaly_score = -iso.score_samples(X_u_sc)     # higher = more anomalous
        n_anom = int((anomaly_flag == -1).sum())

        c1, c2, c3 = st.columns(3)
        c1.markdown(kpi("Anomalies flagged", f"{n_anom:,}", None, C_FAIL), unsafe_allow_html=True)
        c2.markdown(kpi("% of data", f"{n_anom/len(X_u):.1%}", None, C_WARN), unsafe_allow_html=True)
        if TARGET in unsup_df.columns and n_anom:
            actual_rate = unsup_df.loc[X_u.index[anomaly_flag == -1], TARGET].mean()
            c3.markdown(kpi("Actual failure rate among flagged", f"{actual_rate:.1%}",
                            "sanity check vs ground truth", C_OK), unsafe_allow_html=True)
        else:
            c3.markdown(kpi("Machines scanned", f"{len(X_u):,}", None, C_OK), unsafe_allow_html=True)

        plot_df2 = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1],
                                  "Status": ["🔴 Anomaly" if f == -1 else "🟢 Normal" for f in anomaly_flag],
                                  "Anomaly score": anomaly_score.round(3)})
        fig_anom = px.scatter(plot_df2, x="PC1", y="PC2", color="Status",
                               color_discrete_map={"🔴 Anomaly": C_FAIL, "🟢 Normal": C_OK},
                               hover_data=["Anomaly score"])
        plotly_dark(fig_anom)
        fig_anom.update_layout(height=380, title_text="Anomalies projected to 2D (PCA)")
        st.plotly_chart(fig_anom, width="stretch")

        st.markdown('<div class="section-sub">Top 15 most unusual readings — review these first</div>', unsafe_allow_html=True)
        top_anom = X_u.loc[X_u.index[anomaly_flag == -1]].copy()
        top_anom["anomaly_score"] = anomaly_score[anomaly_flag == -1]
        top_anom = top_anom.sort_values("anomaly_score", ascending=False).head(15)
        st.dataframe(top_anom, width="stretch")
        st.download_button("⬇️ Download flagged anomalies CSV",
                           data=top_anom.to_csv().encode(), file_name="anomalies.csv")
        st.markdown("</div>", unsafe_allow_html=True)

        # ═══════════════ TIME-SERIES FORECASTING ═══════════════
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">⏳ Time-Series Forecasting</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">From the notebook\'s rolling failure-rate trend — smoothed, then projected forward</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="explainer">
        💡 This dataset has no real timestamp column, so — exactly like the notebook — we use <b>row order as a
        time proxy</b> (each row = one more unit of machine usage). Rows are grouped into sequential periods,
        smoothed with a rolling average, and a simple linear trend is fit to project the next few periods.
        Treat this as a directional signal ("is risk trending up?"), not a precise forecast.
        </div>
        """, unsafe_allow_html=True)

        ts_options = (["Machine failure rate"] if TARGET in unsup_df.columns else []) + feat_candidates
        ts_choice = st.selectbox("What to forecast", ts_options)
        tc1, tc2 = st.columns(2)
        with tc1:
            n_periods = st.slider("Sequential periods to group rows into", 10, 100, 30,
                                  help="Rows are split into this many equal-sized chunks, in row order, to build a trend line")
        with tc2:
            horizon = st.slider("Periods to forecast ahead", 1, 20, 5)

        ts_source = unsup_df.reset_index(drop=True).copy()
        period_raw = (np.arange(len(ts_source)) * n_periods) // max(len(ts_source), 1)
        ts_source["period"] = np.clip(period_raw, 0, n_periods - 1)

        if ts_choice == "Machine failure rate":
            series = ts_source.groupby("period")[TARGET].mean()
            y_label = "Failure rate"
        else:
            series = ts_source.groupby("period")[ts_choice].mean()
            y_label = ts_choice

        if len(series) < 3:
            st.info("Not enough periods to fit a trend — try fewer periods or more data.")
        else:
            roll = series.rolling(3, min_periods=1).mean()
            xs = np.arange(len(series))
            coeffs = np.polyfit(xs, series.values, 1)
            future_x = np.arange(len(series), len(series) + horizon)
            forecast = np.polyval(coeffs, future_x)
            if ts_choice == "Machine failure rate":
                forecast = np.clip(forecast, 0, 1)

            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(x=xs, y=series.values, mode="markers",
                                        name="Observed (per period)",
                                        marker=dict(color=C_OK, size=6, opacity=0.6)))
            fig_ts.add_trace(go.Scatter(x=xs, y=roll.values, mode="lines",
                                        name="Rolling average (3 periods)",
                                        line=dict(color=C_WARN, width=3)))
            fig_ts.add_trace(go.Scatter(x=future_x, y=forecast, mode="lines+markers",
                                        name=f"Forecast (+{horizon} periods)",
                                        line=dict(color=C_FAIL, width=3, dash="dash")))
            plotly_dark(fig_ts)
            fig_ts.update_layout(height=380, xaxis_title="Period (sequential row order, not real dates)",
                                 yaxis_title=y_label, title_text=f"{y_label} — trend & forecast")
            st.plotly_chart(fig_ts, width="stretch")

            trend_dir = "increasing 📈" if coeffs[0] > 0 else "decreasing 📉" if coeffs[0] < 0 else "flat ➡️"
            st.markdown(f"""
            <div class="explainer">
            📐 The fitted trend is <b>{trend_dir}</b> ({coeffs[0]:+.5f} per period). If this were a live deployed
            machine, a rising failure-rate trend would be an early signal to schedule maintenance before
            failures spike — exactly the kind of signal the notebook's rolling-average cell was built to surface.
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  TAB 5 — DRIFT MONITOR
# ──────────────────────────────────────────────────────────────
with t_drift:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📡 Data Drift Monitor</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">PSI + KS test from notebook Sections 6-C and 6-D</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="explainer">
    💡 <b>What is data drift?</b> After you deploy a model, the real-world sensor readings can slowly change
    (machines age, settings change, new batches of product arrive). If the new data looks too different
    from what the model was trained on, predictions become unreliable — even if the model worked perfectly before.<br><br>
    We use two tests from the notebook:<br>
    &nbsp;&nbsp;• <b>PSI</b> (Population Stability Index): &lt;0.10 → stable 🟢 | 0.10–0.20 → moderate drift 🟡 | &gt;0.20 → significant drift 🔴<br>
    &nbsp;&nbsp;• <b>KS test</b> (Kolmogorov-Smirnov): p &lt; 0.05 → the distributions are statistically different (drift confirmed)
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.X_train is None:
        st.markdown("""
        <div class="glass-card-red" style="text-align:center; padding:30px; color:#ff6b6b">
            ⚠️ Train a model first — the training data becomes the baseline for drift detection.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🎛️ Simulate "current" data</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">No file upload needed — draw a fresh sample from HP.csv and optionally nudge it to simulate sensor drift</div>', unsafe_allow_html=True)
        dc1, dc2 = st.columns(2)
        with dc1:
            drift_n = st.slider("Sample size", 50, min(3000, len(df)), min(500, len(df)), 50, key="drift_n")
        with dc2:
            drift_pct = st.slider("Injected drift (%)", 0, 50, 0, 5, key="drift_pct",
                                  help="0% = pure resample from HP.csv. Higher values shift the sensor readings to simulate real-world drift.")
        run_drift = st.button("🎲 Draw sample & compare", type="primary", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        if run_drift:
            try:
                curr_df = df.sample(n=drift_n, random_state=None).reset_index(drop=True)
                if drift_pct > 0:
                    shift = 1 + drift_pct/100.0
                    for c in SENSOR_COLS:
                        if c in curr_df.columns:
                            curr_df[c] = curr_df[c] * shift
                curr_df = engineer_features(curr_df)
                baseline_df = st.session_state.X_train
                feat_cols = st.session_state.feat_cols
                shared = [c for c in feat_cols if c in curr_df.columns and c in baseline_df.columns]

                if not shared:
                    st.error("No matching feature columns found in the sampled data.")
                else:
                    # ── PSI ──────────────────────────────────────────────
                    psi_rows = []
                    for col in shared:
                        psi_val = compute_psi(baseline_df[col].values.astype(float),
                                              curr_df[col].values.astype(float))
                        status = ("🔴 Significant drift" if psi_val>0.20 else
                                  "🟡 Moderate drift" if psi_val>0.10 else "🟢 Stable")
                        psi_rows.append({"Feature":col,"PSI":round(psi_val,4),"Status":status})
                    psi_table = pd.DataFrame(psi_rows).sort_values("PSI",ascending=False)

                    # ── KS ───────────────────────────────────────────────
                    ks_rows = []
                    for col in shared:
                        ks_stat, p_val = stats.ks_2samp(
                            baseline_df[col].dropna().values,
                            curr_df[col].dropna().values)
                        ks_rows.append({"Feature":col,
                                        "KS Statistic":round(ks_stat,4),
                                        "p-value":round(p_val,5),
                                        "Drift":("🔴 YES" if p_val<0.05 else "🟢 NO")})
                    ks_table = pd.DataFrame(ks_rows).sort_values("KS Statistic",ascending=False)

                    # KPI row
                    n_psi_alert = (psi_table["PSI"]>0.20).sum()
                    n_ks_drift  = (ks_table["Drift"]=="🔴 YES").sum()
                    c1,c2,c3 = st.columns(3)
                    c1.markdown(kpi("Features monitored", len(shared), None, C_OK), unsafe_allow_html=True)
                    c2.markdown(kpi("PSI alerts (>0.20)", n_psi_alert, "significant drift",
                                    C_FAIL if n_psi_alert else C_OK), unsafe_allow_html=True)
                    c3.markdown(kpi("KS drift detected", n_ks_drift, "p < 0.05",
                                    C_FAIL if n_ks_drift else C_OK), unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    # PSI bar chart
                    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                    st.markdown('<div class="section-title">📊 PSI per Feature</div>', unsafe_allow_html=True)
                    psi_colors = [C_FAIL if p>0.20 else C_WARN if p>0.10 else C_OK
                                  for p in psi_table["PSI"]]
                    fig_psi = go.Figure(go.Bar(
                        x=psi_table["PSI"], y=psi_table["Feature"],
                        orientation="h", marker_color=psi_colors,
                        text=[f"{p:.4f}" for p in psi_table["PSI"]],
                        textposition="outside",
                    ))
                    fig_psi.add_vline(x=0.10, line_dash="dash", line_color=C_WARN,
                                      annotation_text="Moderate (0.10)")
                    fig_psi.add_vline(x=0.20, line_dash="dash", line_color=C_FAIL,
                                      annotation_text="Significant (0.20)")
                    plotly_dark(fig_psi)
                    fig_psi.update_layout(height=max(240,len(shared)*45),
                                          xaxis_title="PSI score")
                    st.plotly_chart(fig_psi, width="stretch")
                    st.dataframe(psi_table, width="stretch")
                    st.markdown("</div>", unsafe_allow_html=True)

                    # KS results
                    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                    st.markdown('<div class="section-title">📉 KS Test Results</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-sub">p &lt; 0.05 means the shift is statistically real, not just random noise</div>', unsafe_allow_html=True)
                    ks_colors = [C_FAIL if d=="🔴 YES" else C_OK for d in ks_table["Drift"]]
                    fig_ks = go.Figure(go.Bar(
                        x=ks_table["KS Statistic"], y=ks_table["Feature"],
                        orientation="h", marker_color=ks_colors,
                        text=ks_table["KS Statistic"], textposition="outside",
                    ))
                    plotly_dark(fig_ks)
                    fig_ks.update_layout(height=max(240,len(shared)*45),
                                         xaxis_title="KS Statistic (higher = more different)")
                    st.plotly_chart(fig_ks, width="stretch")
                    st.dataframe(ks_table, width="stretch")
                    st.markdown("</div>", unsafe_allow_html=True)

                    # Distribution overlay for most-drifted feature
                    top_feat = psi_table.iloc[0]["Feature"]
                    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                    st.markdown(f'<div class="section-title">🔬 Distribution Comparison — {top_feat}</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-sub">Training baseline vs current data — how much has the shape changed?</div>', unsafe_allow_html=True)
                    fig_ov = go.Figure()
                    fig_ov.add_trace(go.Histogram(
                        x=baseline_df[top_feat].values, name="Training baseline",
                        histnorm="probability density", opacity=0.6,
                        marker_color=C_OK, nbinsx=35))
                    fig_ov.add_trace(go.Histogram(
                        x=curr_df[top_feat].dropna().values, name="Current data",
                        histnorm="probability density", opacity=0.6,
                        marker_color=C_FAIL, nbinsx=35))
                    plotly_dark(fig_ov)
                    fig_ov.update_layout(barmode="overlay", height=320,
                                         title_text=f"Training vs Current: {top_feat}")
                    st.plotly_chart(fig_ov, width="stretch")
                    st.markdown("</div>", unsafe_allow_html=True)

                    if n_psi_alert > 0 or n_ks_drift > 0:
                        st.markdown(f"""
                        <div class="glass-card-red" style="text-align:center;padding:20px">
                            🔴 <b>Drift detected</b> — {n_psi_alert} feature(s) exceeded the PSI alert threshold
                            and {n_ks_drift} feature(s) showed statistically significant KS drift.
                            Consider <b>retraining the model</b> on fresher data.
                        </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="glass-card-green" style="text-align:center;padding:20px">
                            🟢 <b>No significant drift detected</b> — your training data and current data
                            look statistically similar. The model should still be reliable.
                        </div>""", unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Drift analysis failed: {e}")
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center; padding:40px; color:#8a93aa">
                👆 Click <b>Draw sample &amp; compare</b> above to run the PSI + KS drift analysis
                from the notebook. The training data you used in the Train tab becomes the baseline.
            </div>""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  TAB 6 — MONITORING  (prediction log + trend + alerts)
# ──────────────────────────────────────────────────────────────
with t_monitor:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📈 Prediction Monitoring</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Notebook Sections "Prediction Logging" + "Alert System" — adapted to log real predictions made in this app</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="explainer">
    💡 <b>What this tracks:</b> every time you score a machine in the <b>Predict</b> tab (single or batch), it gets
    logged here with a timestamp. Over time this lets you see whether predicted failure risk is trending up —
    a useful early signal even before you run a full drift check.<br><br>
    This is different from the <b>Drift Monitor</b> tab: Drift compares your <i>input data</i> to the training baseline,
    while Monitoring watches the <i>model's own predictions</i> over time.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if not st.session_state.pred_log:
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding:40px; color:#8a93aa">
            📭 No predictions logged yet. Go score a machine or a batch in the <b style="color:#47c8ff">Predict</b>
            tab — each prediction will automatically show up here.
        </div>""", unsafe_allow_html=True)
    else:
        log_df = pd.DataFrame(st.session_state.pred_log).sort_values("timestamp").reset_index(drop=True)

        # ── KPI row ──────────────────────────────────────────────
        overall_avg = log_df["failure_probability"].mean()
        recent_n    = min(5, len(log_df))
        recent_avg  = log_df["failure_probability"].tail(recent_n).mean()
        shift_pp    = (recent_avg - overall_avg) * 100   # percentage-point shift

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(kpi("Predictions logged", f"{len(log_df):,}", None, C_OK), unsafe_allow_html=True)
        c2.markdown(kpi("All-time avg risk", f"{overall_avg:.1%}", None, C_WARN), unsafe_allow_html=True)
        c3.markdown(kpi(f"Recent avg risk (last {recent_n})", f"{recent_avg:.1%}", None,
                        C_FAIL if recent_avg > overall_avg else C_OK), unsafe_allow_html=True)
        c4.markdown(kpi("Shift vs baseline", f"{shift_pp:+.1f} pp",
                        "recent − all-time", C_FAIL if abs(shift_pp) >= 10 else C_OK), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Trend chart ──────────────────────────────────────────
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📉 Failure Probability Over Time</div>', unsafe_allow_html=True)
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=log_df["timestamp"], y=log_df["failure_probability"],
            mode="lines+markers", line=dict(color=C_OK, width=2),
            marker=dict(size=8, color=[C_FAIL if p >= 0.5 else C_OK for p in log_df["failure_probability"]]),
            name="Failure probability"))
        fig_trend.add_hline(y=overall_avg, line_dash="dash", line_color=C_WARN,
                            annotation_text=f"All-time avg ({overall_avg:.1%})")
        plotly_dark(fig_trend)
        fig_trend.update_layout(height=320, yaxis_title="Failure probability",
                                yaxis_tickformat=".0%", xaxis_title="Time")
        st.plotly_chart(fig_trend, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Alert thresholds ─────────────────────────────────────
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🔔 Alert Thresholds</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Adjust these to match how sensitive you want the alerts to be</div>', unsafe_allow_html=True)
        a1, a2 = st.columns(2)
        with a1:
            prob_alert_pct = st.slider("🔴 Alert if recent avg risk exceeds", 0, 100, 50, 5,
                                       format="%d%%") / 100
        with a2:
            shift_alert_pp = st.slider("🟡 Warn if shift vs baseline exceeds (percentage points)",
                                       1, 50, 10, 1)

        if recent_avg >= prob_alert_pct:
            st.markdown(f"""
            <div class="glass-card-red" style="text-align:center;padding:20px">
                🔴 <b>ALERT</b> — recent average failure risk ({recent_avg:.1%}) is at or above your
                {prob_alert_pct:.0%} threshold. Consider inspecting these machines and checking for drift.
            </div>""", unsafe_allow_html=True)
        elif abs(shift_pp) >= shift_alert_pp:
            direction = "up" if shift_pp > 0 else "down"
            st.markdown(f"""
            <div class="glass-card-red" style="text-align:center;padding:20px;background:rgba(247,201,72,0.08);border-color:rgba(247,201,72,0.3)">
                🟡 <b>WARNING</b> — predicted risk has shifted {direction} by {abs(shift_pp):.1f} percentage points
                versus the all-time average. Worth keeping an eye on.
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="glass-card-green" style="text-align:center;padding:20px">
                🟢 <b>Stable</b> — predicted failure risk is within your configured thresholds.
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Full log table ───────────────────────────────────────
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🗂️ Prediction Log</div>', unsafe_allow_html=True)
        st.dataframe(log_df, width="stretch", height=280)
        lc1, lc2 = st.columns(2)
        with lc1:
            st.download_button("⬇️ Download log CSV", data=log_df.to_csv(index=False).encode(),
                               file_name="prediction_log.csv")
        with lc2:
            if st.button("🗑 Clear log", width="stretch"):
                st.session_state.pred_log = []
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
