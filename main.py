"""
AutoML Studio — End-to-End EDA · Preprocessing · ML · Model Dashboard
======================================================================
Run with:  streamlit run app.py

Features:
  1–18  Core EDA, preprocessing, single-model training & evaluation
  19    Model Comparison Dashboard   (all models, 8+ metrics, ranked table + charts)
  20    Interactive Model Drill-Down (per-model visuals, overfitting analysis, SHAP)
  21    Prediction Interface         (manual form + batch CSV upload → download)
  22    UI/UX enhancements           (Plotly, cards, radar, dynamic dropdowns)
  23    Technical                    (dict cache, metrics DataFrame, st.cache_resource)
  PLUS  PCA dimensionality reduction, Statistical Radar Plot, expanded model registry

Bug-fixes applied vs previous version:
  ✅  Removed unused `import math as m`
  ✅  SHAP import wrapped in try/except — app runs even if shap is not installed
  ✅  build_metrics_df: removed model.feature_names_in_ (not universal across sklearn)
  ✅  build_metrics_df: replaced bare `return` stmts with proper exceptions
  ✅  ss_defaults now includes pca_model + using_pca
  ✅  Disabled placeholder download buttons removed — real buttons served from expander
  ✅  run_prediction: uses passed preprocessor/pca_model arguments, not session_state
  ✅  apply_preprocessing: session_state writes removed (pure function)
  ✅  plot_stat_spider: moved before show_eda_section (clean ordering)
  ✅  train_all_models: uses hasattr(m, "random_state") consistently
  ✅  PCA component count clamped to actual feature count
  ✅  All 4-value return from apply_preprocessing handled in every caller
"""

# ── Standard library ──────────────────────────────────────────────────────────
import io
import pickle
import warnings
import copy

warnings.filterwarnings("ignore")

# ── SHAP — optional (graceful fallback if not installed) ─────────────────────
try:
    import shap as _shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from scipy import stats

# ── Sklearn — classification ──────────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# ── Sklearn — regression ──────────────────────────────────────────────────────
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    AdaBoostRegressor, HistGradientBoostingRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

# ── Sklearn — utilities ───────────────────────────────────────────────────────
from sklearn.preprocessing import (
    MinMaxScaler, StandardScaler, RobustScaler,
    OrdinalEncoder, OneHotEncoder,
)
from sklearn.decomposition import PCA
from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV,
)
from sklearn.metrics import (
    # Classification
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    # Regression
    mean_absolute_error, mean_squared_error, r2_score,
    explained_variance_score, median_absolute_error,
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoML Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem; font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title { color: #6b7280; font-size: 1rem; margin-bottom: 2rem; }
    .metric-card {
        background: #f8fafc; border: 1px solid #e2e8f0;
        border-radius: 12px; padding: 1rem 1.2rem; text-align: center;
    }
    .metric-card .value { font-size: 1.8rem; font-weight: 700; color: #1e293b; }
    .metric-card .label { font-size: 0.8rem; color: #64748b; margin-top: 0.2rem; }
    .section-header {
        font-size: 1.3rem; font-weight: 700; color: #1e293b;
        border-left: 4px solid #667eea; padding-left: 0.8rem;
        margin: 1.5rem 0 1rem 0;
    }
    .info-box {
        background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px;
        padding: 0.8rem 1rem; color: #1d4ed8; font-size: 0.9rem; margin: 0.5rem 0;
    }
    .warn-box {
        background: #fefce8; border: 1px solid #fde68a; border-radius: 8px;
        padding: 0.8rem 1rem; color: #92400e; font-size: 0.9rem; margin: 0.5rem 0;
    }
    .success-box {
        background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px;
        padding: 0.8rem 1rem; color: #166534; font-size: 0.9rem; margin: 0.5rem 0;
    }
    .best-model-card {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        border: 2px solid #667eea; border-radius: 12px;
        padding: 1.2rem 1.5rem; margin: 1rem 0;
    }
    div[data-testid="stSidebar"] { background: #f1f5f9; }
    .stButton > button { border-radius: 8px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL REGISTRIES
# ─────────────────────────────────────────────────────────────────────────────
CLASSIFICATION_MODELS = {
    "Logistic Regression":       LogisticRegression(max_iter=1000),
    "Decision Tree Classifier":  DecisionTreeClassifier(),
    "Random Forest Classifier":  RandomForestClassifier(),
    "K-Nearest Neighbours":      KNeighborsClassifier(),
    "Support Vector Machine":    SVC(),
}

REGRESSION_MODELS = {
    "Linear Regression":                LinearRegression(),
    "Ridge Regression":                 Ridge(),
    "Lasso Regression":                 Lasso(),
    "ElasticNet":                       ElasticNet(),
    "Decision Tree Regressor":          DecisionTreeRegressor(),
    "Random Forest Regressor":          RandomForestRegressor(),
    "Gradient Boosting Regressor":      GradientBoostingRegressor(),
    "AdaBoost Regressor":               AdaBoostRegressor(),
    "K-Nearest Neighbours Regressor":   KNeighborsRegressor(),
    "Support Vector Regressor":         SVR(),
    "Hist Gradient Boosting Regressor": HistGradientBoostingRegressor(),
}

# ─────────────────────────────────────────────────────────────────────────────
# HYPERPARAMETER GRIDS
# ─────────────────────────────────────────────────────────────────────────────
PARAM_GRIDS = {
    # Classification
    "Logistic Regression":       {"C": [0.01, 0.1, 1, 10], "solver": ["lbfgs", "liblinear"]},
    "Decision Tree Classifier":  {"max_depth": [None, 5, 10, 20], "min_samples_split": [2, 5, 10]},
    "Random Forest Classifier":  {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10],
                                   "min_samples_split": [2, 5]},
    "K-Nearest Neighbours":      {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"]},
    "Support Vector Machine":    {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"]},
    # Regression
    "Linear Regression":                {},
    "Ridge Regression":                 {"alpha": [0.01, 0.1, 1, 10, 100]},
    "Lasso Regression":                 {"alpha": [0.001, 0.01, 0.1, 1, 10]},
    "ElasticNet":                       {"alpha": [0.01, 0.1, 1], "l1_ratio": [0.2, 0.5, 0.8]},
    "Decision Tree Regressor":          {"max_depth": [None, 5, 10, 20],
                                         "min_samples_split": [2, 5, 10],
                                         "min_samples_leaf": [1, 2, 5]},
    "Random Forest Regressor":          {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10],
                                         "min_samples_split": [2, 5], "min_samples_leaf": [1, 2]},
    "Gradient Boosting Regressor":      {"n_estimators": [100, 200], "learning_rate": [0.01, 0.1, 0.2],
                                         "max_depth": [3, 5, 7]},
    "AdaBoost Regressor":               {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 1]},
    "Hist Gradient Boosting Regressor": {"learning_rate": [0.01, 0.1], "max_depth": [None, 5, 10],
                                         "max_iter": [100, 200]},
    "K-Nearest Neighbours Regressor":   {"n_neighbors": [3, 5, 7, 11],
                                         "weights": ["uniform", "distance"], "p": [1, 2]},
    "Support Vector Regressor":         {"C": [0.1, 1, 10], "kernel": ["rbf", "linear", "poly"],
                                         "gamma": ["scale", "auto"]},
}

PLOTLY_COLORS = px.colors.qualitative.Vivid

MODEL_TYPE_DEFINITIONS = {
    "Regression": (
        "Predicts a continuous numeric value such as price, demand, temperature, or sales.",
        [
            "Use when the target is a number on a scale.",
            "Examples: house price, revenue, delivery time.",
            "Common metrics: MAE, RMSE, R².",
        ],
    ),
    "Classification": (
        "Predicts a category or class label such as spam vs not spam or high vs low risk.",
        [
            "Use when the target belongs to discrete groups.",
            "Examples: churn / no churn, fraud / legit.",
            "Common metrics: Accuracy, Precision, Recall, F1 Score.",
        ],
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# GENERIC HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def fig_to_bytes(fig) -> io.BytesIO:
    """Render a matplotlib figure to PNG bytes and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return buf


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def model_to_pickle_bytes(obj) -> bytes:
    buf = io.BytesIO()
    pickle.dump(obj, buf)
    buf.seek(0)
    return buf.read()


def metric_card_html(value, label: str) -> str:
    return (
        f'<div class="metric-card">'
        f'<div class="value">{value}</div>'
        f'<div class="label">{label}</div>'
        f'</div>'
    )


# ─────────────────────────────────────────────────────────────────────────────
# STATISTICAL RADAR PLOT  (defined before show_eda_section to avoid any
#                          forward-reference confusion)
# ─────────────────────────────────────────────────────────────────────────────
def plot_stat_spider(df: pd.DataFrame, selected_cols: list) -> go.Figure:
    """
    Build a normalised radar / spider chart of key descriptive statistics
    (Mean, Median, Mode, Skewness, Kurtosis) for the selected columns.
    """
    stats_rows = []
    for col in selected_cols:
        data = df[col].dropna()
        mode_val = float(data.mode().iloc[0]) if not data.mode().empty else 0.0
        stats_rows.append({
            "Column":   col,
            "Mean":     data.mean(),
            "Median":   data.median(),
            "Mode":     mode_val,
            "Skewness": data.skew(),
            "Kurtosis": data.kurt(),
        })

    stats_df = pd.DataFrame(stats_rows)
    stat_axes = ["Mean", "Median", "Mode", "Skewness", "Kurtosis"]

    # Normalise each axis independently so different-scale columns are comparable
    norm_df = stats_df.copy()
    for ax in stat_axes:
        max_val = norm_df[ax].abs().max()
        if max_val != 0:
            norm_df[ax] = norm_df[ax] / max_val

    fig = go.Figure()
    for _, row in norm_df.iterrows():
        r_vals = [row[a] for a in stat_axes] + [row[stat_axes[0]]]   # close loop
        theta  = stat_axes + [stat_axes[0]]
        fig.add_trace(go.Scatterpolar(
            r=r_vals, theta=theta,
            fill="toself", name=row["Column"],
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True)),
        title="Statistical Radar Plot (normalised)",
        height=500,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SHAP EXPLAINABILITY  (graceful — returns None when unavailable)
# ─────────────────────────────────────────────────────────────────────────────
def plot_shap_summary(model, X_train: pd.DataFrame,
                      X_sample: pd.DataFrame, model_name: str):
    """
    Generate a SHAP summary plot.
    Returns PNG bytes on success, None on failure / shap not installed.
    """
    if not SHAP_AVAILABLE:
        return None

    try:
        # Sub-sample for performance
        n_sample = min(300, len(X_sample))
        X_s = X_sample.sample(n_sample, random_state=42) if len(X_sample) > n_sample else X_sample

        if hasattr(model, "feature_importances_"):
            # Tree-based — use fast TreeExplainer
            explainer  = _shap.TreeExplainer(model)
            shap_vals  = explainer.shap_values(X_s)
        else:
            # Generic KernelExplainer — use a small background sample
            n_bg = min(50, len(X_train))
            bg   = X_train.sample(n_bg, random_state=42) if len(X_train) > n_bg else X_train
            explainer = _shap.KernelExplainer(model.predict, bg)
            shap_vals = explainer.shap_values(X_s, nsamples=100, silent=True)

        fig, ax = plt.subplots(figsize=(9, 5))
        _shap.summary_plot(shap_vals, X_s, show=False)
        return fig_to_bytes(fig)

    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 1. FILE UPLOAD & VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Load CSV or Excel; raises ValueError on unknown extension."""
    name = file_name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))
    raise ValueError(f"Unsupported file type: '{file_name}'. Upload CSV or Excel.")


def show_upload_section():
    st.markdown('<div class="section-header">📂 Upload Dataset</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Recommended max size: 200 MB",
    )
    if uploaded is None:
        st.info("👆 Upload a file to get started.")
        return None

    with st.spinner("Reading file…"):
        try:
            df = load_data(uploaded.getvalue(), uploaded.name)
        except Exception as exc:
            st.error(f"❌ Could not load file — {exc}")
            return None

    st.success(f"✅ **{uploaded.name}** loaded successfully!")

    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in [
        (c1, f"{df.shape[0]:,}",             "Rows"),
        (c2, str(df.shape[1]),               "Columns"),
        (c3, f"{df.isnull().sum().sum():,}", "Missing Cells"),
        (c4, f"{df.duplicated().sum():,}",   "Duplicates"),
    ]:
        col.markdown(metric_card_html(val, lbl), unsafe_allow_html=True)

    st.markdown("#### Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("#### Column Info")
    st.dataframe(pd.DataFrame({
        "Column":   df.columns,
        "Dtype":    df.dtypes.values.astype(str),
        "Non-Null": df.notnull().sum().values,
        "Null":     df.isnull().sum().values,
        "Null %":   (df.isnull().mean() * 100).round(2).values,
        "Unique":   df.nunique().values,
    }), use_container_width=True)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. EDA
# ─────────────────────────────────────────────────────────────────────────────
def show_eda_section(df: pd.DataFrame):
    st.markdown('<div class="section-header">🔍 Exploratory Data Analysis</div>',
                unsafe_allow_html=True)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    # ── Summary statistics ───────────────────────────────────────────────────
    with st.expander("📊 Summary Statistics", expanded=True):
        if num_cols:
            st.dataframe(df[num_cols].describe().T.round(4), use_container_width=True)
        else:
            st.warning("No numeric columns found.")

    # ── Missing value heatmap ────────────────────────────────────────────────
    with st.expander("🕳️ Missing Value Heatmap"):
        miss = df.isnull().sum()[df.isnull().sum() > 0]
        if miss.empty:
            st.success("No missing values — dataset is complete! 🎉")
        else:
            fig, ax = plt.subplots(figsize=(max(8, len(miss) * 0.7), 4))
            sns.heatmap(df.isnull().T, cbar=False, yticklabels=True, cmap="viridis", ax=ax)
            ax.set_title("Missing Value Map (yellow = missing)")
            st.image(fig_to_bytes(fig), use_container_width=True)

    # ── Distributions ────────────────────────────────────────────────────────
    with st.expander("📈 Distributions — Histogram & KDE"):
        if not num_cols:
            st.warning("No numeric columns available.")
        else:
            sel = st.multiselect("Select columns to plot", num_cols,
                                  default=num_cols[:min(4, len(num_cols))])
            if sel:
                ncols = min(3, len(sel))
                nrows = (len(sel) + ncols - 1) // ncols
                fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
                axes = np.array(axes).flatten()
                for i, col in enumerate(sel):
                    data = df[col].dropna()
                    axes[i].hist(data, bins=30, color="#667eea", alpha=0.6,
                                 density=True, label="Hist")
                    try:
                        kde = stats.gaussian_kde(data)
                        xs  = np.linspace(data.min(), data.max(), 200)
                        axes[i].plot(xs, kde(xs), color="#764ba2", lw=2, label="KDE")
                    except Exception:
                        pass
                    axes[i].set_title(col)
                    axes[i].legend(fontsize=8)
                for j in range(len(sel), len(axes)):
                    axes[j].set_visible(False)
                fig.tight_layout()
                st.image(fig_to_bytes(fig), use_container_width=True)

    # ── Boxplots ─────────────────────────────────────────────────────────────
    with st.expander("📦 Boxplots (Outlier Visualisation)"):
        if not num_cols:
            st.warning("No numeric columns available.")
        else:
            sel = st.multiselect("Select columns", num_cols,
                                  default=num_cols[:min(4, len(num_cols))], key="box_sel")
            if sel:
                ncols = min(3, len(sel))
                nrows = (len(sel) + ncols - 1) // ncols
                fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
                axes = np.array(axes).flatten()
                for i, col in enumerate(sel):
                    axes[i].boxplot(
                        df[col].dropna(), patch_artist=True,
                        boxprops=dict(facecolor="#667eea", color="#764ba2"),
                    )
                    axes[i].set_title(col)
                for j in range(len(sel), len(axes)):
                    axes[j].set_visible(False)
                fig.tight_layout()
                st.image(fig_to_bytes(fig), use_container_width=True)

    # ── Count plots ──────────────────────────────────────────────────────────
    with st.expander("🔢 Count Plots (Categorical Columns)"):
        if not cat_cols:
            st.info("No categorical columns found.")
        else:
            sel = st.multiselect("Select categorical columns", cat_cols,
                                  default=cat_cols[:min(3, len(cat_cols))], key="cat_sel")
            if sel:
                ncols = min(2, len(sel))
                nrows = (len(sel) + ncols - 1) // ncols
                fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 5 * nrows))
                axes = np.array(axes).flatten()
                for i, col in enumerate(sel):
                    vc = df[col].value_counts().head(20)
                    axes[i].bar(vc.index.astype(str), vc.values, color="#667eea")
                    axes[i].set_title(f"{col} — Value Counts")
                    axes[i].tick_params(axis="x", rotation=45)
                for j in range(len(sel), len(axes)):
                    axes[j].set_visible(False)
                fig.tight_layout()
                st.image(fig_to_bytes(fig), use_container_width=True)

    # ── Statistical Radar Plot ────────────────────────────────────────────────
    with st.expander("🕸️ Statistical Radar Plot (Mean, Median, Mode, Skewness, Kurtosis)"):
        if not num_cols:
            st.warning("No numeric columns available for radar plot.")
        else:
            selected_radar = st.multiselect(
                "Select numeric columns (recommended: max 3–5)",
                num_cols,
                default=num_cols[:min(3, len(num_cols))],
                key="radar_cols",
            )
            if selected_radar:
                st.plotly_chart(
                    plot_stat_spider(df, selected_radar), use_container_width=True
                )
            else:
                st.info("Select at least one column.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. CORRELATION ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def show_correlation_section(df: pd.DataFrame):
    st.markdown('<div class="section-header">🔗 Correlation Analysis</div>',
                unsafe_allow_html=True)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(num_cols) < 2:
        st.warning("Need ≥ 2 numeric columns for correlation analysis.")
        return

    method = st.radio("Correlation Method", ["Pearson", "Spearman", "Kendall"], horizontal=True)
    corr   = df[num_cols].corr(method=method.lower())

    fig = px.imshow(
        corr, text_auto=".2f", aspect="auto",
        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        title=f"{method} Correlation Matrix",
    )
    fig.update_layout(height=max(400, len(num_cols) * 40))
    st.plotly_chart(fig, use_container_width=True)

    high_corr = [
        (num_cols[i], num_cols[j], round(abs(corr.iloc[i, j]), 3))
        for i in range(len(num_cols))
        for j in range(i + 1, len(num_cols))
        if abs(corr.iloc[i, j]) >= 0.85
    ]
    if high_corr:
        st.warning("⚠️ **Multicollinearity Detected** — pairs with |r| ≥ 0.85:")
        st.dataframe(pd.DataFrame(high_corr, columns=["Feature A", "Feature B", "|r|"]),
                     use_container_width=True)
        st.markdown(
            '<div class="info-box">💡 Highly correlated features carry redundant information. '
            'Consider dropping one from each pair before modelling.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.success("✅ No severe multicollinearity detected (threshold |r| = 0.85).")


# ─────────────────────────────────────────────────────────────────────────────
# 4. FEATURE & TARGET SELECTION
# ─────────────────────────────────────────────────────────────────────────────
def show_feature_selection(df: pd.DataFrame):
    st.markdown('<div class="section-header">🎯 Feature & Target Selection</div>',
                unsafe_allow_html=True)

    target = st.selectbox("Select Target Variable", ["— select —"] + df.columns.tolist())
    if target == "— select —":
        st.info("Please select a target variable to continue.")
        return None, None, None

    features = st.multiselect(
        "Select Feature Columns",
        [c for c in df.columns if c != target],
        default=[c for c in df.columns if c != target],
    )
    if not features:
        st.error("❌ Please select at least one feature column.")
        return None, None, None

    detected_problem_type = (
        "Classification"
        if (df[target].dtype == object or df[target].nunique() <= 20)
        else "Regression"
    )
    st.markdown(
        f'<div class="info-box">🤖 Detected problem type: <b>{detected_problem_type}</b> '
        f'(target has {df[target].nunique()} unique values)</div>',
        unsafe_allow_html=True,
    )
    return target, features, detected_problem_type


def show_model_type_dashboard() -> str | None:
    st.markdown('<div class="section-header">🧭 Model Type Dashboard</div>',
                unsafe_allow_html=True)

    current_target = st.session_state.get("target")
    detected_type = st.session_state.get("detected_problem_type")
    if current_target is None:
        st.info("Select a target variable first in the Features tab, then choose the model type here.")

    if detected_type is not None:
        st.markdown(
            f'<div class="info-box">Suggested by target preview: <b>{detected_type}</b></div>',
            unsafe_allow_html=True,
        )

    model_type = st.radio(
        "Choose the type of model you want to create",
        ["Regression", "Classification"],
        horizontal=True,
        index=0 if st.session_state.get("problem_type") != "Classification" else 1,
        key="model_type_choice",
    )

    cols = st.columns(2)
    for col, model_name in zip(cols, ["Regression", "Classification"]):
        summary, bullets = MODEL_TYPE_DEFINITIONS[model_name]
        active = model_type == model_name
        card_style = (
            "background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%); "
            "border: 2px solid #667eea;"
            if active else
            "background: #f8fafc; border: 1px solid #e2e8f0;"
        )
        with col:
            st.markdown(
                f'<div class="metric-card" style="text-align:left; {card_style} min-height: 210px;">'
                f'<div class="value" style="font-size:1.15rem; margin-bottom:0.4rem;">{model_name}</div>'
                f'<div class="label" style="font-size:0.95rem; line-height:1.5; color:#334155;">{summary}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown("\n".join([f"- {item}" for item in bullets]))

    if detected_type is not None and model_type != detected_type:
        st.warning(
            f"The selected model type ({model_type}) does not match the target hint ({detected_type}). "
            "You can still continue if you intentionally want to override the suggestion."
        )

    st.session_state["problem_type"] = model_type
    return model_type


# ─────────────────────────────────────────────────────────────────────────────
# 5. DATA PREPROCESSING  (pure function — no session_state writes)
# ─────────────────────────────────────────────────────────────────────────────
def apply_preprocessing(df: pd.DataFrame, features: list, target: str,
                        cfg: dict) -> tuple:
    """
    Applies: outlier removal → imputation → encoding → scaling → optional PCA.

    Returns
    -------
    X_df        : pd.DataFrame   preprocessed features
    y           : pd.Series      target
    ct          : ColumnTransformer (fitted)
    pca_model   : PCA | None     (fitted if use_pca=True, else None)
    """
    X = df[features].copy()
    y = df[target].copy()

    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    # ── Outlier removal ──────────────────────────────────────────────────────
    if cfg["outlier"] == "IQR" and num_cols:
        mask = pd.Series(True, index=X.index)
        for col in num_cols:
            q1, q3 = X[col].quantile(0.25), X[col].quantile(0.75)
            iqr    = q3 - q1
            mask  &= X[col].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        n_removed = (~mask).sum()
        X, y = X[mask], y[mask]
        st.info(f"IQR: removed {n_removed} outlier rows → {len(X):,} remaining.")

    elif cfg["outlier"] == "Z-Score" and num_cols:
        z    = np.abs(stats.zscore(X[num_cols].fillna(X[num_cols].median())))
        mask = (z < 3).all(axis=1)
        n_removed = (~mask).sum()
        X, y = X[mask], y[mask]
        st.info(f"Z-Score: removed {n_removed} outlier rows → {len(X):,} remaining.")

    # ── Numeric pipeline ─────────────────────────────────────────────────────
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if cfg["scaling"] == "StandardScaler":
        num_steps.append(("scaler", StandardScaler()))
    elif cfg["scaling"] == "MinMaxScaler":
        num_steps.append(("scaler", MinMaxScaler()))
    elif cfg["scaling"] == "RobustScaler":
        num_steps.append(("scaler", RobustScaler()))

    # ── Categorical pipeline ─────────────────────────────────────────────────
    enc = cfg["encoding"]
    if enc == "One-Hot":
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
    elif enc in ("Label", "Ordinal"):
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
    else:
        cat_pipe = "drop"

    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        raise ValueError("No columns available for preprocessing.")

    ct    = ColumnTransformer(transformers, remainder="drop")
    X_arr = ct.fit_transform(X)

    try:
        feat_names = ct.get_feature_names_out()
    except Exception:
        feat_names = [f"feature_{i}" for i in range(X_arr.shape[1])]

    X_df = pd.DataFrame(X_arr, columns=feat_names, index=X.index)

    # ── PCA (optional) ───────────────────────────────────────────────────────
    pca_model = None
    if cfg.get("use_pca", False):
        # Clamp n_components to actual feature count — prevents ValueError
        n_comp    = min(int(cfg.get("n_components", 5)), X_df.shape[1])
        pca_model = PCA(n_components=n_comp)
        X_pca     = pca_model.fit_transform(X_df)
        X_df      = pd.DataFrame(
            X_pca,
            columns=[f"PCA_{i + 1}" for i in range(n_comp)],
            index=X_df.index,
        )
        explained = pca_model.explained_variance_ratio_.cumsum()[-1] * 100
        st.info(
            f"PCA: reduced to {n_comp} components, "
            f"explaining **{explained:.1f}%** of variance."
        )

    return X_df, y, ct, pca_model


# ─────────────────────────────────────────────────────────────────────────────
# 6. TRAIN-TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────
def split_data(X, y, test_size: float, random_state: int,
               shuffle: bool, problem_type: str):
    stratify = None
    if shuffle and problem_type == "Classification":
        value_counts = y.value_counts(dropna=False)
        if len(value_counts) > 1 and value_counts.min() >= 2:
            stratify = y
    try:
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state,
            shuffle=shuffle, stratify=stratify,
        )
    except Exception:
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=shuffle
        )


# ─────────────────────────────────────────────────────────────────────────────
# 7-9. SINGLE MODEL TRAINING (with optional hyperparameter tuning)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_single_model(_X_train, _y_train, model_name: str,
                       problem_type: str, tuning: str, random_state: int):
    """Train one model with optional GridSearch / RandomizedSearch. Cached."""
    registry   = CLASSIFICATION_MODELS if problem_type == "Classification" else REGRESSION_MODELS
    base_model = copy.deepcopy(registry[model_name])

    # Set random_state only if the model supports it
    if hasattr(base_model, "random_state"):
        base_model.set_params(random_state=random_state)

    scoring    = "accuracy" if problem_type == "Classification" else "neg_root_mean_squared_error"
    param_grid = PARAM_GRIDS.get(model_name, {})

    if tuning == "GridSearchCV" and param_grid:
        search = GridSearchCV(base_model, param_grid, cv=3, scoring=scoring, n_jobs=-1)
        search.fit(_X_train, _y_train)
        return search.best_estimator_, search.best_params_, round(search.best_score_, 4)

    elif tuning == "RandomizedSearchCV" and param_grid:
        search = RandomizedSearchCV(
            base_model, param_grid, n_iter=10, cv=3,
            scoring=scoring, n_jobs=-1, random_state=random_state,
        )
        search.fit(_X_train, _y_train)
        return search.best_estimator_, search.best_params_, round(search.best_score_, 4)

    else:
        base_model.fit(_X_train, _y_train)
        return base_model, {}, None


# ─────────────────────────────────────────────────────────────────────────────
# 19. TRAIN ALL MODELS FOR DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_all_models(_X_train, _y_train, problem_type: str,
                     random_state: int) -> dict:
    """
    Train every model in the appropriate registry on the same split.
    Returns { model_name: fitted_model }.
    """
    registry = (CLASSIFICATION_MODELS if problem_type == "Classification"
                else REGRESSION_MODELS)
    trained  = {}
    for name, proto in registry.items():
        m = copy.deepcopy(proto)
        
        if "random_state" in m.get_params():
            m.set_params(random_state=random_state)

        m.fit(_X_train, _y_train)
        trained[name] = m
    return trained


# ─────────────────────────────────────────────────────────────────────────────
# 10. METRICS COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────
def _mape(y_true, y_pred) -> float:
    """Mean Absolute Percentage Error — ignores zero targets."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    nz = y_true != 0
    if nz.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100)


def _adj_r2(r2: float, n: int, p: int) -> float:
    """Adjusted R² = 1 - (1-R²)(n-1)/(n-p-1)."""
    return 1 - (1 - r2) * (n - 1) / (n - p - 1) if n > p + 1 else np.nan


def regression_metrics_extended(y_true, y_pred, n_features: int) -> dict:
    """All 8 regression evaluation metrics."""
    n    = len(y_true)
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    return {
        "MAE":              round(mae,  4),
        "MSE":              round(mse,  4),
        "RMSE":             round(rmse, 4),
        "R²":               round(r2,   4),
        "Adjusted R²":      round(_adj_r2(r2, n, n_features), 4),
        "Explained Var":    round(explained_variance_score(y_true, y_pred), 4),
        "MAPE (%)":         round(_mape(y_true, y_pred), 4),
        "Median Abs Error": round(median_absolute_error(y_true, y_pred), 4),
    }


def classification_metrics_dict(y_true, y_pred) -> tuple:
    """Return (metrics_dict, confusion_matrix_ndarray)."""
    avg = "weighted"
    return (
        {
            "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
            "Precision": round(precision_score(y_true, y_pred, average=avg, zero_division=0), 4),
            "Recall":    round(recall_score(y_true, y_pred,    average=avg, zero_division=0), 4),
            "F1 Score":  round(f1_score(y_true, y_pred,        average=avg, zero_division=0), 4),
        },
        confusion_matrix(y_true, y_pred),
    )


def build_metrics_df(trained_models: dict,
                     X_train, X_test, y_train, y_test,
                     problem_type: str) -> pd.DataFrame:
    """
    Compute test + train metrics for every trained model.
    Raises RuntimeError if called before training — never returns None.

    NOTE: We intentionally do NOT use model.feature_names_in_ because
    not all sklearn estimators populate that attribute (e.g. LinearRegression,
    SVR, KNeighborsRegressor).  The caller is responsible for ensuring the
    same preprocessing was applied to both X_train and X_test.
    """
    if not trained_models:
        raise RuntimeError("No trained models provided to build_metrics_df.")
    if X_test is None or y_test is None:
        raise RuntimeError("Test data is None — run the preprocessing pipeline first.")

    rows = []
    for name, model in trained_models.items():
        try:
            y_pred_test  = model.predict(X_test)
            y_pred_train = model.predict(X_train)
        except Exception as exc:
            st.warning(f"⚠️ Could not get predictions from **{name}**: {exc}")
            continue

        row = {"Model": name}
        if problem_type == "Regression":
            test_m   = regression_metrics_extended(y_test, y_pred_test, X_test.shape[1])
            row.update(test_m)
            train_r2 = r2_score(y_train, y_pred_train)
            row["Train R²"]    = round(train_r2, 4)
            row["Overfit Gap"] = round(train_r2 - test_m["R²"], 4)
        else:
            test_m, _ = classification_metrics_dict(y_test, y_pred_test)
            row.update(test_m)
            train_acc = accuracy_score(y_train, y_pred_train)
            row["Train Accuracy"] = round(train_acc, 4)
            row["Overfit Gap"]    = round(train_acc - test_m["Accuracy"], 4)

        rows.append(row)

    if not rows:
        raise RuntimeError("All models failed to produce predictions.")

    return pd.DataFrame(rows).set_index("Model")


# ─────────────────────────────────────────────────────────────────────────────
# 11 & 22. PLOTLY VISUALISATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def plotly_actual_vs_predicted(y_test, y_pred_test, y_train, y_pred_train, title: str):
    """Side-by-side scatter: test predictions vs train predictions."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Test Set: Actual vs Predicted",
                        "Train Set: Actual vs Predicted"],
    )
    # — Test panel
    mn = min(float(np.min(y_test)),  float(np.min(y_pred_test)))
    mx = max(float(np.max(y_test)),  float(np.max(y_pred_test)))
    fig.add_trace(go.Scatter(x=list(y_test), y=list(y_pred_test), mode="markers",
                              marker=dict(color="#667eea", opacity=0.6, size=6), name="Test"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                              line=dict(color="red", dash="dash"), name="Perfect fit"),
                  row=1, col=1)
    # — Train panel
    mn2 = min(float(np.min(y_train)), float(np.min(y_pred_train)))
    mx2 = max(float(np.max(y_train)), float(np.max(y_pred_train)))
    fig.add_trace(go.Scatter(x=list(y_train), y=list(y_pred_train), mode="markers",
                              marker=dict(color="#764ba2", opacity=0.4, size=5), name="Train"),
                  row=1, col=2)
    fig.add_trace(go.Scatter(x=[mn2, mx2], y=[mn2, mx2], mode="lines",
                              line=dict(color="red", dash="dash"), showlegend=False),
                  row=1, col=2)
    fig.update_xaxes(title_text="Actual",    row=1, col=1)
    fig.update_xaxes(title_text="Actual",    row=1, col=2)
    fig.update_yaxes(title_text="Predicted", row=1, col=1)
    fig.update_layout(title=title, height=430)
    return fig


def plotly_residuals(y_test, y_pred, title: str):
    """Residual scatter + histogram side by side."""
    residuals = np.array(y_test) - np.array(y_pred)
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Residuals vs Predicted", "Residual Distribution"])
    fig.add_trace(go.Scatter(x=list(y_pred), y=list(residuals), mode="markers",
                              marker=dict(color="#667eea", opacity=0.6, size=6), name="Residual"),
                  row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
    fig.add_trace(go.Histogram(x=residuals, nbinsx=30, name="Distribution",
                                marker_color="#764ba2", opacity=0.75), row=1, col=2)
    fig.update_xaxes(title_text="Predicted", row=1, col=1)
    fig.update_yaxes(title_text="Residual",  row=1, col=1)
    fig.update_xaxes(title_text="Residual",  row=1, col=2)
    fig.update_layout(title=title, height=400)
    return fig


def plotly_feature_importance(model, feature_names: list, model_name: str):
    """Horizontal bar chart of feature importances — tree-based models only."""
    if not hasattr(model, "feature_importances_"):
        return None
    imp   = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    top_n = imp.tail(20)
    fig   = px.bar(
        x=top_n.values, y=top_n.index, orientation="h",
        labels={"x": "Importance", "y": "Feature"},
        title=f"{model_name} — Feature Importances (Top 20)",
        color=top_n.values, color_continuous_scale="Viridis",
    )
    fig.update_layout(coloraxis_showscale=False, height=max(350, len(top_n) * 24))
    return fig


def plotly_confusion_matrix(cm, labels: list, model_name: str):
    fig = px.imshow(
        cm, text_auto=True, x=labels, y=labels,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual"),
        title=f"{model_name} — Confusion Matrix",
    )
    fig.update_layout(height=max(350, len(labels) * 60))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 19. MODEL COMPARISON DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
def show_comparison_tab(metrics_df: pd.DataFrame, problem_type: str,
                        all_models: dict):
    st.markdown('<div class="section-header">📊 All-Model Metrics Comparison</div>',
                unsafe_allow_html=True)

    rank_col   = "R²" if problem_type == "Regression" else "Accuracy"
    best_model = metrics_df[rank_col].idxmax()
    best_val   = metrics_df.loc[best_model, rank_col]

    st.markdown(
        f'<div class="best-model-card">'
        f'🏆 <b>Best Model:</b> {best_model} &nbsp;|&nbsp; '
        f'<b>{rank_col}:</b> {best_val}</div>',
        unsafe_allow_html=True,
    )

    hidden = {"Train R²", "Train Accuracy", "Overfit Gap"}

    def highlight_best(row):
        bg = "#e8f5e9" if row.name == best_model else ""
        return [f"background-color: {bg}"] * len(row)

    display_df = metrics_df.drop(
        columns=[c for c in hidden if c in metrics_df.columns], errors="ignore"
    )
    st.dataframe(
        display_df.style.apply(highlight_best, axis=1).format(precision=4),
        use_container_width=True,
    )

    st.markdown("---")
    st.markdown("#### 📈 Bar Chart Comparison")
    metric_cols = [c for c in metrics_df.columns if c not in hidden]
    sel_metrics = st.multiselect(
        "Select metrics to compare", metric_cols,
        default=metric_cols[:min(4, len(metric_cols))],
        key="cmp_metrics_sel",
    )
    if sel_metrics:
        plot_long = (
            metrics_df[sel_metrics]
            .reset_index()
            .melt(id_vars="Model", var_name="Metric", value_name="Score")
        )
        fig = px.bar(plot_long, x="Model", y="Score", color="Metric",
                     barmode="group", title="Model Performance — Side-by-Side",
                     color_discrete_sequence=PLOTLY_COLORS)
        fig.update_layout(height=430, xaxis_tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)

    # Radar chart — classification only
    if problem_type == "Classification":
        r_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1 Score"]
                  if c in metrics_df.columns]
        if r_cols:
            st.markdown("#### 🕸️ Radar Chart")
            fig_r = go.Figure()
            for i, (mname, row) in enumerate(metrics_df[r_cols].iterrows()):
                vals = row.tolist()
                fig_r.add_trace(go.Scatterpolar(
                    r=vals + [vals[0]], theta=r_cols + [r_cols[0]],
                    fill="toself", name=mname,
                    line_color=PLOTLY_COLORS[i % len(PLOTLY_COLORS)],
                ))
            fig_r.update_layout(polar=dict(radialaxis=dict(range=[0, 1])),
                                 showlegend=True, height=430)
            st.plotly_chart(fig_r, use_container_width=True)

    # ── Working download buttons for every model ──────────────────────────────
    st.markdown("---")
    st.markdown("#### 💾 Download Trained Models")
    dl_cols = st.columns(min(4, len(all_models)))
    for col, (mname, mdl) in zip(
        dl_cols * (len(all_models) // len(dl_cols) + 1),
        all_models.items(),
    ):
        col.download_button(
            f"⬇️ {mname}",
            model_to_pickle_bytes(mdl),
            file_name=f"{mname.replace(' ', '_').lower()}.pkl",
            mime="application/octet-stream",
            key=f"dl_cmp_{mname}",
        )


# ─────────────────────────────────────────────────────────────────────────────
# 20. INTERACTIVE MODEL DRILL-DOWN
# ─────────────────────────────────────────────────────────────────────────────
def show_drilldown_tab(trained_models: dict, metrics_df: pd.DataFrame,
                       X_train, X_test, y_train, y_test,
                       feature_names: list, problem_type: str):
    st.markdown('<div class="section-header">🔬 Model Drill-Down</div>',
                unsafe_allow_html=True)

    model_name = st.selectbox("Select a model to inspect",
                               list(trained_models.keys()), key="drilldown_sel")
    model = trained_models[model_name]

    y_pred_test  = model.predict(X_test)
    y_pred_train = model.predict(X_train)

    # ── Metric cards ─────────────────────────────────────────────────────────
    row     = metrics_df.loc[model_name]
    hidden  = {"Train R²", "Train Accuracy", "Overfit Gap"}
    items   = [(k, v) for k, v in row.items() if k not in hidden]

    for chunk in [items[:4], items[4:8]]:
        if chunk:
            cols = st.columns(len(chunk))
            for col, (name, val) in zip(cols, chunk):
                col.markdown(metric_card_html(val, name), unsafe_allow_html=True)

    st.markdown("---")

    # ── Overfitting / Underfitting indicator ──────────────────────────────────
    gap = row.get("Overfit Gap")
    if gap is not None:
        if gap > 0.15:
            st.markdown(
                f'<div class="warn-box">⚠️ <b>Likely Overfitting</b> — '
                f'Train-Test gap = {gap:.4f}. Try regularisation or pruning.</div>',
                unsafe_allow_html=True,
            )
        elif gap < -0.05:
            st.markdown(
                '<div class="warn-box">⚠️ <b>Possible Underfitting</b> — '
                'Test score exceeds train. Model may be too simple.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="success-box">✅ <b>Good Generalisation</b> — '
                f'Train-Test gap = {gap:.4f}.</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Visualisations ────────────────────────────────────────────────────────
    if problem_type == "Regression":
        st.plotly_chart(
            plotly_actual_vs_predicted(
                y_test, y_pred_test, y_train, y_pred_train,
                f"{model_name} — Prediction Analysis",
            ), use_container_width=True,
        )
        st.plotly_chart(
            plotly_residuals(y_test, y_pred_test, f"{model_name} — Residual Analysis"),
            use_container_width=True,
        )
        abs_err = np.abs(np.array(y_test) - y_pred_test)
        st.plotly_chart(
            px.histogram(x=abs_err, nbins=40,
                         title=f"{model_name} — Absolute Error Distribution",
                         labels={"x": "Absolute Error", "y": "Count"},
                         color_discrete_sequence=["#667eea"]),
            use_container_width=True,
        )
    else:  # Classification
        labels = sorted(list(set(y_test.unique().tolist())))
        cm     = confusion_matrix(y_test, y_pred_test)
        st.plotly_chart(
            plotly_confusion_matrix(cm, [str(l) for l in labels], model_name),
            use_container_width=True,
        )
        train_acc = accuracy_score(y_train, y_pred_train)
        test_acc  = accuracy_score(y_test,  y_pred_test)
        st.plotly_chart(
            go.Figure(go.Bar(
                x=["Train Accuracy", "Test Accuracy"],
                y=[train_acc, test_acc],
                marker_color=["#667eea", "#764ba2"],
                text=[f"{train_acc:.4f}", f"{test_acc:.4f}"],
                textposition="auto",
            )).update_layout(
                title=f"{model_name} — Train vs Test Accuracy",
                yaxis=dict(range=[0, 1.05]), height=350,
            ),
            use_container_width=True,
        )

    # ── Feature importance ────────────────────────────────────────────────────
    fi_fig = plotly_feature_importance(model, feature_names, model_name)
    if fi_fig:
        st.plotly_chart(fi_fig, use_container_width=True)
    else:
        st.info(f"ℹ️ Feature importance not available for **{model_name}** "
                f"(tree-based models only).")

    # ── SHAP explainability ───────────────────────────────────────────────────
    st.markdown("### 🔍 SHAP Feature Impact (Explainability)")
    if not SHAP_AVAILABLE:
        st.info("Install the `shap` library (`pip install shap`) to enable SHAP explanations.")
    else:
        st.markdown(
            '<div class="info-box">💡 SHAP shows how each feature pushes predictions '
            'above or below the baseline value.</div>',
            unsafe_allow_html=True,
        )
        with st.spinner("Generating SHAP explanation (may take a moment for large data)…"):
            shap_img = plot_shap_summary(model, X_train, X_test, model_name)

        if shap_img:
            st.image(shap_img, use_container_width=True)
        else:
            st.warning("⚠️ SHAP explanation could not be generated for this model.")


# ─────────────────────────────────────────────────────────────────────────────
# 21. PREDICTION INTERFACE
# ─────────────────────────────────────────────────────────────────────────────
def show_prediction_tab(trained_models: dict, metrics_df: pd.DataFrame,
                        preprocessor,         # fitted ColumnTransformer
                        pca_model,            # fitted PCA | None
                        original_features: list,
                        df_ref: pd.DataFrame,
                        target: str,
                        problem_type: str):
    st.markdown('<div class="section-header">🎲 Prediction Interface</div>',
                unsafe_allow_html=True)

    rank_col   = "R²" if problem_type == "Regression" else "Accuracy"
    best_model = metrics_df[rank_col].idxmax()

    model_name = st.selectbox(
        "Model for prediction",
        list(trained_models.keys()),
        index=list(trained_models.keys()).index(best_model),
        key="pred_model_sel",
    )
    model = trained_models[model_name]
    score = metrics_df.loc[model_name, rank_col]
    st.markdown(
        f'<div class="info-box">Using <b>{model_name}</b> — {rank_col}: <b>{score}</b></div>',
        unsafe_allow_html=True,
    )

    # ── Shared prediction helper — uses PASSED args, not session_state ────────
    def run_prediction(input_df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies the fitted preprocessor (and PCA if present) then calls
        model.predict.  Uses the arguments passed into show_prediction_tab —
        NOT st.session_state — so the function is self-contained.
        """
        X_raw  = input_df[original_features].copy()

        # Step 1: Preprocessing (ColumnTransformer)
        X_proc = preprocessor.transform(X_raw)
        try:
            col_names = preprocessor.get_feature_names_out()
        except Exception:
            col_names = [f"f_{i}" for i in range(X_proc.shape[1])]
        X_proc = pd.DataFrame(X_proc, columns=col_names, index=X_raw.index)

        # Step 2: PCA (optional)
        if pca_model is not None:
            X_arr  = pca_model.transform(X_proc)
            X_proc = pd.DataFrame(
                X_arr,
                columns=[f"PCA_{i + 1}" for i in range(X_arr.shape[1])],
                index=X_raw.index,
            )

        # Step 3: Predict
        preds  = model.predict(X_proc)
        result = input_df.copy()
        result["Prediction"] = preds
        return result

    # ── Input mode ────────────────────────────────────────────────────────────
    mode = st.radio("Input Mode",
                    ["✏️ Manual Entry", "📤 Batch Upload (CSV)"],
                    horizontal=True)

    if mode == "✏️ Manual Entry":
        st.markdown("#### Enter Feature Values")
        input_vals   = {}
        cols_per_row = 3
        groups       = [original_features[i:i + cols_per_row]
                        for i in range(0, len(original_features), cols_per_row)]

        for grp in groups:
            ui_cols = st.columns(len(grp))
            for ui_col, feat in zip(ui_cols, grp):
                dtype = df_ref[feat].dtype
                with ui_col:
                    if np.issubdtype(dtype, np.number):
                        mn, mx, med = (float(df_ref[feat].min()),
                                       float(df_ref[feat].max()),
                                       float(df_ref[feat].median()))
                        input_vals[feat] = st.number_input(
                            feat, min_value=mn, max_value=mx, value=med,
                            key=f"pi_{feat}",
                        )
                    else:
                        opts = df_ref[feat].dropna().unique().tolist()
                        input_vals[feat] = st.selectbox(feat, opts, key=f"pi_{feat}")

        if st.button("🔮 Predict", type="primary", key="manual_pred_btn"):
            try:
                result = run_prediction(pd.DataFrame([input_vals]))
                pred   = result["Prediction"].iloc[0]
                if problem_type == "Classification":
                    st.success(f"### 🏷️ Predicted Class: **{pred}**")
                else:
                    st.success(f"### 📐 Predicted Value: **{pred:.4f}**")
                st.balloons()
            except Exception as exc:
                st.error(f"❌ Prediction failed: {exc}")
                st.exception(exc)

    else:  # Batch upload
        batch_file = st.file_uploader("Upload a CSV for batch prediction",
                                       type=["csv"], key="batch_upload")
        if batch_file is not None:
            try:
                batch_df = pd.read_csv(io.BytesIO(batch_file.getvalue()))
                st.info(f"Uploaded: **{len(batch_df):,}** rows, {batch_df.shape[1]} columns")
                st.dataframe(batch_df.head(5), use_container_width=True)

                missing = [f for f in original_features if f not in batch_df.columns]
                if missing:
                    st.error(f"❌ Missing required columns: {missing}")
                else:
                    if st.button("🔮 Run Batch Prediction", type="primary",
                                 key="batch_pred_btn"):
                        with st.spinner("Running predictions…"):
                            result_df = run_prediction(batch_df)

                        st.success(f"✅ Predictions complete for {len(result_df):,} rows.")
                        preview = (["Prediction"] +
                                   [c for c in result_df.columns if c != "Prediction"])
                        st.dataframe(result_df[preview].head(20), use_container_width=True)

                        # Distribution chart
                        if problem_type == "Regression":
                            fig_d = px.histogram(
                                result_df, x="Prediction", nbins=40,
                                title="Prediction Distribution",
                                color_discrete_sequence=["#667eea"],
                            )
                        else:
                            vc = result_df["Prediction"].value_counts().reset_index()
                            vc.columns = ["Class", "Count"]
                            fig_d = px.bar(vc, x="Class", y="Count",
                                           title="Predicted Class Distribution",
                                           color_discrete_sequence=["#667eea"])
                        st.plotly_chart(fig_d, use_container_width=True)

                        st.download_button(
                            "⬇️ Download Predictions CSV",
                            df_to_csv_bytes(result_df),
                            file_name="predictions.csv",
                            mime="text/csv",
                        )
            except Exception as exc:
                st.error(f"❌ Error processing batch file: {exc}")
                st.exception(exc)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — PIPELINE CONTROLS
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar() -> dict:
    st.sidebar.markdown("## ⚙️ Pipeline Controls")
    st.sidebar.markdown("---")

    st.sidebar.markdown("### 🔤 Encoding")
    enc_raw = st.sidebar.radio(
        "Categorical Encoding",
        ["One-Hot", "Label (Ordinal)", "Ordinal", "None"],
        index=0,
    )
    enc_map = {"One-Hot": "One-Hot", "Label (Ordinal)": "Label",
               "Ordinal": "Ordinal", "None": "None"}

    st.sidebar.markdown("### 🚨 Outlier Handling")
    outlier = st.sidebar.radio("Method", ["None", "IQR", "Z-Score"], index=0)

    st.sidebar.markdown("### ⚖️ Feature Scaling")
    scaling = st.sidebar.radio(
        "Scaler", ["None", "StandardScaler", "MinMaxScaler", "RobustScaler"], index=1
    )

    st.sidebar.markdown("### 📉 Dimensionality Reduction (PCA)")
    use_pca      = st.sidebar.checkbox("Enable PCA", value=False)
    n_components = None
    if use_pca:
        n_components = st.sidebar.slider("Number of Components", 2, 20, 5)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ✂️ Train-Test Split")
    test_size    = st.sidebar.slider("Test Size", 0.10, 0.40, 0.20, 0.05)
    random_state = st.sidebar.number_input("Random State", 0, 9999, 42)
    shuffle      = st.sidebar.checkbox("Shuffle Data", value=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔧 Hyperparameter Tuning")
    tuning = st.sidebar.radio(
        "Tuning Strategy",
        ["None", "GridSearchCV", "RandomizedSearchCV"],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<small style='color:#94a3b8'>AutoML Studio v3 • Streamlit</small>",
        unsafe_allow_html=True,
    )

    return {
        "encoding":     enc_map[enc_raw],
        "outlier":      outlier,
        "scaling":      scaling if scaling != "None" else "None",
        "use_pca":      use_pca,
        "n_components": n_components,
        "test_size":    test_size,
        "random_state": int(random_state),
        "shuffle":      shuffle,
        "tuning":       tuning,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    st.markdown('<div class="main-title">🤖 AutoML Studio</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">'
        'End-to-End EDA · Preprocessing · PCA · ML · Model Dashboard · Predictions'
        '</div>',
        unsafe_allow_html=True,
    )

    sidebar_cfg = render_sidebar()

    # ── Detect pipeline changes and reset downstream state ────────────────────
    pipeline_sig = (
        sidebar_cfg["encoding"],
        sidebar_cfg["outlier"],
        sidebar_cfg["scaling"],
        sidebar_cfg["use_pca"],
        sidebar_cfg["n_components"],
        st.session_state.get("problem_type"),
    )
    if "prev_pipeline_sig" not in st.session_state:
        st.session_state["prev_pipeline_sig"] = pipeline_sig

    if st.session_state["prev_pipeline_sig"] != pipeline_sig:
        for k in ["model", "all_models", "metrics_df",
                  "X_train", "X_test", "y_train", "y_test",
                  "feature_names", "preprocessor", "pca_model", "X_transformed"]:
            st.session_state[k] = None
        st.session_state["prev_pipeline_sig"] = pipeline_sig
        st.warning("⚠️ Preprocessing settings changed — please retrain the model.")

    tabs = st.tabs([
        "📂 Upload",
        "🔍 EDA",
        "🔗 Correlation",
        "🎯 Features",
        "🧭 Model Type",
        "🤖 Modelling",
        "📈 Evaluation",
        "📊 Dashboard",
    ])

    # ── Session state defaults ────────────────────────────────────────────────
    ss_defaults = {
        "df":            None,
        "target":        None,
        "features":      None,
        "detected_problem_type": None,
        "problem_type":  None,
        "X_train":       None,
        "X_test":        None,
        "y_train":       None,
        "y_test":        None,
        "model":         None,
        "feature_names": None,
        "best_params":   None,
        "best_score":    None,
        "preprocessor":  None,
        "pca_model":     None,   # ← PCA model (None if PCA disabled)
        "using_pca":     False,  # ← convenience flag
        "X_transformed": None,
        "all_models":    None,
        "metrics_df":    None,
    }
    for k, v in ss_defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ── TAB 1: Upload ─────────────────────────────────────────────────────────
    with tabs[0]:
        df = show_upload_section()
        if df is not None:
            if (st.session_state["df"] is None
                    or not df.equals(st.session_state["df"])):
                for k in ss_defaults:
                    st.session_state[k] = ss_defaults[k]
            st.session_state["df"] = df

    df = st.session_state["df"]
    if df is None:
        for tab in tabs[1:]:
            with tab:
                st.info("📂 Please upload a dataset first (Tab 1).")
        return

    # ── TAB 2: EDA ────────────────────────────────────────────────────────────
    with tabs[1]:
        show_eda_section(df)

    # ── TAB 3: Correlation ────────────────────────────────────────────────────
    with tabs[2]:
        show_correlation_section(df)

    # ── TAB 4: Feature Selection ──────────────────────────────────────────────
    with tabs[3]:
        target, features, problem_type = show_feature_selection(df)
        if target:
            st.session_state["target"]       = target
            st.session_state["features"]     = features
            st.session_state["detected_problem_type"] = problem_type
            st.markdown("#### Selected Feature Summary")
            st.dataframe(df[features + [target]].head(8), use_container_width=True)

    # ── TAB 5: Model Type Dashboard ──────────────────────────────────────────
    with tabs[4]:
        target = st.session_state["target"]
        features = st.session_state["features"]
        if not target or not features:
            st.info("📂 Please complete the Features tab first, then choose Regression or Classification here.")
        else:
            show_model_type_dashboard()

    # ── TAB 6: Single Model Training ──────────────────────────────────────────
    with tabs[5]:
        st.markdown('<div class="section-header">🤖 Single Model Training</div>',
                    unsafe_allow_html=True)

        target       = st.session_state["target"]
        features     = st.session_state["features"]
        problem_type = st.session_state["problem_type"]

        if not target or not features:
            st.info("📂 Please select target and features in the Features tab first.")
        elif not problem_type:
            st.info("🧭 Please choose Regression or Classification in the Model Type tab first.")
        else:
            registry   = (CLASSIFICATION_MODELS if problem_type == "Classification"
                          else REGRESSION_MODELS)
            model_name = st.selectbox("Choose Model", list(registry.keys()))
            tuning     = sidebar_cfg["tuning"]

            if st.button("🚀 Run Pipeline & Train Model", type="primary",
                         key="train_single"):
                try:
                    with st.spinner("Preprocessing…"):
                        X_df, y, ct, pca_mdl = apply_preprocessing(
                            df, features, target, sidebar_cfg
                        )
                        st.session_state["preprocessor"]  = ct
                        st.session_state["pca_model"]     = pca_mdl
                        st.session_state["using_pca"]     = pca_mdl is not None
                        st.session_state["X_transformed"] = X_df

                    st.markdown("**Preprocessed Feature Preview**")
                    st.dataframe(X_df.head(5), use_container_width=True)

                    with st.spinner("Splitting data…"):
                        X_tr, X_te, y_tr, y_te = split_data(
                            X_df, y,
                            sidebar_cfg["test_size"],
                            sidebar_cfg["random_state"],
                            sidebar_cfg["shuffle"],
                            problem_type,
                        )
                        st.info(f"Train: **{len(X_tr):,}** | Test: **{len(X_te):,}** rows")
                        st.session_state.update({
                            "X_train": X_tr, "X_test": X_te,
                            "y_train": y_tr, "y_test": y_te,
                            "feature_names": list(X_df.columns),
                        })
                        # Invalidate dashboard — data has changed
                        st.session_state["all_models"] = None
                        st.session_state["metrics_df"] = None

                    spin_msg = (f"Training {model_name} with {tuning}…"
                                if tuning != "None" else f"Training {model_name}…")
                    with st.spinner(spin_msg):
                        model, best_params, best_score = train_single_model(
                            X_tr, y_tr, model_name, problem_type,
                            tuning, sidebar_cfg["random_state"],
                        )
                        st.session_state["model"]       = model
                        st.session_state["best_params"] = best_params
                        st.session_state["best_score"]  = best_score

                    st.success(f"✅ **{model_name}** trained successfully!")

                    if best_params:
                        st.markdown("**Best Hyperparameters**")
                        st.json(best_params)
                    if best_score is not None:
                        st.info(f"Best CV Score: **{best_score}**")

                    # Downloads
                    st.markdown("---")
                    st.markdown("#### 💾 Downloads")
                    c1, c2 = st.columns(2)
                    with c1:
                        cleaned = pd.concat([
                            X_df.reset_index(drop=True),
                            y.reset_index(drop=True).rename(target),
                        ], axis=1)
                        st.download_button(
                            "⬇️ Download Cleaned Dataset (CSV)",
                            df_to_csv_bytes(cleaned),
                            file_name="cleaned_dataset.csv",
                            mime="text/csv",
                        )
                    with c2:
                        st.download_button(
                            "⬇️ Download Model (.pkl)",
                            model_to_pickle_bytes(model),
                            file_name=f"{model_name.replace(' ', '_').lower()}.pkl",
                            mime="application/octet-stream",
                        )

                except Exception as exc:
                    st.error(f"❌ Pipeline error: {exc}")
                    st.exception(exc)

    # ── TAB 7: Single Model Evaluation ────────────────────────────────────────
    with tabs[6]:
        st.markdown('<div class="section-header">📈 Single Model Evaluation</div>',
                    unsafe_allow_html=True)

        model        = st.session_state["model"]
        X_train      = st.session_state["X_train"]
        X_test       = st.session_state["X_test"]
        y_train      = st.session_state["y_train"]
        y_test       = st.session_state["y_test"]
        problem_type = st.session_state["problem_type"]
        feat_names   = st.session_state["feature_names"]

        if model is None or X_test is None:
            st.info("🤖 Please train a model first (Modelling tab).")
        else:
            y_pred_test  = model.predict(X_test)
            y_pred_train = model.predict(X_train)

            if problem_type == "Regression":
                metrics = regression_metrics_extended(y_test, y_pred_test,
                                                       X_test.shape[1])
            else:
                metrics, cm = classification_metrics_dict(y_test, y_pred_test)

            items = list(metrics.items())
            for chunk in [items[:4], items[4:]]:
                if chunk:
                    cols = st.columns(len(chunk))
                    for col, (name, val) in zip(cols, chunk):
                        col.markdown(metric_card_html(val, name), unsafe_allow_html=True)

            st.markdown("---")

            if problem_type == "Classification":
                labels = sorted(list(set(y_test.unique().tolist())))
                st.plotly_chart(
                    plotly_confusion_matrix(cm, [str(l) for l in labels], "Selected Model"),
                    use_container_width=True,
                )
            else:
                st.plotly_chart(
                    plotly_actual_vs_predicted(
                        y_test, y_pred_test, y_train, y_pred_train, "Selected Model"
                    ),
                    use_container_width=True,
                )
                st.plotly_chart(
                    plotly_residuals(y_test, y_pred_test, "Selected Model"),
                    use_container_width=True,
                )

            fi_fig = plotly_feature_importance(model, feat_names, "Selected Model")
            if fi_fig:
                st.plotly_chart(fi_fig, use_container_width=True)

    # ── TAB 8: DASHBOARD (19, 20, 21) ─────────────────────────────────────────
    with tabs[7]:
        st.markdown('<div class="section-header">📊 Model Dashboard</div>',
                    unsafe_allow_html=True)

        target       = st.session_state["target"]
        features     = st.session_state["features"]
        problem_type = st.session_state["problem_type"]
        X_train      = st.session_state["X_train"]
        X_test       = st.session_state["X_test"]
        y_train      = st.session_state["y_train"]
        y_test       = st.session_state["y_test"]
        preprocessor = st.session_state["preprocessor"]
        pca_model    = st.session_state["pca_model"]
        feat_names   = st.session_state["feature_names"]

        if X_train is None or preprocessor is None:
            st.info(
                "🤖 Complete the **Modelling** tab first to preprocess & split the data, "
                "then return here to train and compare all models."
            )
        elif not problem_type:
            st.info("🧭 Choose Regression or Classification in the Model Type tab first.")
        else:
            st.markdown(
                '<div class="info-box">'
                '🚀 Click <b>Train ALL Models</b> to train every model in the registry '
                'on the same preprocessed split and compare them across 8 metrics.'
                '</div>',
                unsafe_allow_html=True,
            )

            if st.button("🚀 Train ALL Models & Build Dashboard",
                         type="primary", key="train_all_btn"):
                with st.spinner("Training all models…"):
                    try:
                        all_models = train_all_models(
                            X_train, y_train, problem_type, sidebar_cfg["random_state"]
                        )
                        metrics_df = build_metrics_df(
                            all_models, X_train, X_test, y_train, y_test, problem_type
                        )
                        st.session_state["all_models"] = all_models
                        st.session_state["metrics_df"] = metrics_df
                        st.success(f"✅ Trained {len(all_models)} models — explore below.")
                    except Exception as exc:
                        st.error(f"❌ Error: {exc}")
                        st.exception(exc)

            all_models = st.session_state["all_models"]
            metrics_df = st.session_state["metrics_df"]

            if all_models is None:
                st.info("👆 Click **Train ALL Models** to populate the dashboard.")
            else:
                # Download expander
                with st.expander("💾 Download All Trained Models"):
                    dl_cols = st.columns(min(4, len(all_models)))
                    for col, (mname, mdl) in zip(
                        dl_cols * (len(all_models) // len(dl_cols) + 1),
                        all_models.items(),
                    ):
                        col.download_button(
                            f"⬇️ {mname}",
                            model_to_pickle_bytes(mdl),
                            file_name=f"{mname.replace(' ', '_').lower()}.pkl",
                            mime="application/octet-stream",
                            key=f"dl_{mname}",
                        )

                # Three sub-tabs
                dash_tabs = st.tabs([
                    "📋 Model Comparison",
                    "🔬 Model Drill-Down",
                    "🎲 Predictions",
                ])

                with dash_tabs[0]:
                    show_comparison_tab(metrics_df, problem_type, all_models)

                with dash_tabs[1]:
                    show_drilldown_tab(
                        all_models, metrics_df,
                        X_train, X_test, y_train, y_test,
                        feat_names, problem_type,
                    )

                with dash_tabs[2]:
                    show_prediction_tab(
                        all_models, metrics_df,
                        preprocessor, pca_model,   # ← passed explicitly
                        features, df, target, problem_type,
                    )


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
