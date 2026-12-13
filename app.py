import os
import sys
import json
import tempfile
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import shap
import streamlit as st

# Ensure relative paths work both locally and when deployed on Streamlit Cloud
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
DEFAULT_DATA_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "data", "raw", "datasetsmall.csv"))

from features import load_consumption_matrix, extract_behavioral_features

st.set_page_config(
    page_title="Smart Grid NTL & Electricity Theft Auditing",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(ARTIFACTS_DIR, "catboost_theft_model.pkl"))
    with open(os.path.join(ARTIFACTS_DIR, "model_metadata.json"), "r") as f:
        meta = json.load(f)
    explainer = shap.TreeExplainer(model)
    return model, meta, explainer


@st.cache_data(persist="disk", show_spinner="Scoring smart meters (cached after first run)...")
def score_dataset(file_path: str, n_days: int, feature_names: list):
    model, _, _ = load_artifacts()
    ids, daily_df, y_true = load_consumption_matrix(file_path, n_days=n_days)
    X = extract_behavioral_features(daily_df)[feature_names]
    probs = model.predict_proba(X)[:, 1]
    return ids, daily_df, X, probs, y_true


def load_or_build_default_cache(default_path: str, n_days: int, feature_names: list):
    cache_file = os.path.join(ARTIFACTS_DIR, "sgcc_precomputed.pkl")
    if os.path.exists(cache_file):
        return joblib.load(cache_file)
    data = score_dataset(default_path, n_days, feature_names)
    joblib.dump(data, cache_file, compress=3)
    return data


def assign_risk_tier(prob: float) -> str:
    if prob >= 0.80:
        return "Tier 1: Critical"
    elif prob >= 0.60:
        return "Tier 2: High"
    elif prob >= 0.40:
        return "Tier 3: Moderate"
    return "Tier 4: Low"


st.title("⚡ Smart Grid Non-Technical Loss (NTL) & Electricity Theft Audit")
st.markdown("Production behavioral anomaly scoring with 34 multi-scale features and SHAP explainability.")

model_path = os.path.join(ARTIFACTS_DIR, "catboost_theft_model.pkl")
if not os.path.exists(model_path):
    st.error("Model artifacts not found in `notebooks/artifacts/`. Run `02_train_evaluate.ipynb` first.")
    st.stop()

model, meta, explainer = load_artifacts()
feature_names = meta["feature_names"]

# Sidebar Data Input
st.sidebar.header("1. Load Smart Meter Data")
default_path = st.sidebar.text_input("Local Dataset Path", DEFAULT_DATA_PATH)
uploaded_file = st.sidebar.file_uploader("Or Upload SGCC (.csv) / London (.tsf)", type=["csv", "tsf"])

precomputed_path = os.path.join(ARTIFACTS_DIR, "sgcc_precomputed.pkl")

if uploaded_file is not None:
    tmp_path = os.path.join(tempfile.gettempdir(), f"uploaded_{uploaded_file.name}")
    if not os.path.exists(tmp_path):
        with open(tmp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
    ids, daily_df, X, probs, y_true = score_dataset(tmp_path, meta["n_days"], feature_names)
elif default_path == DEFAULT_DATA_PATH and (os.path.exists(precomputed_path) or os.path.exists(default_path)):
    ids, daily_df, X, probs, y_true = load_or_build_default_cache(default_path, meta["n_days"], feature_names)
elif os.path.exists(default_path):
    ids, daily_df, X, probs, y_true = score_dataset(default_path, meta["n_days"], feature_names)
else:
    st.warning("Provide a valid local path or upload a `.csv` / `.tsf` meter file in the sidebar.")
    st.stop()

audit_df = pd.DataFrame({
    "CONS_NO": ids,
    "Theft_Probability": np.round(probs, 4),
    "Risk_Tier": [assign_risk_tier(p) for p in probs],
    "Mean_kWh": np.round(X["mean_kwh"].values, 2),
    "Zero_Days_Ratio": np.round(X["zero_days_ratio"].values, 3),
    "Half_Shift_Ratio": np.round(X["half_ratio"].values, 3),
    "Linear_Slope": np.round(X["linear_slope"].values, 4),
})
if y_true is not None:
    audit_df["Actual_Flag"] = y_true

audit_df = audit_df.sort_values("Theft_Probability", ascending=False).reset_index(drop=True)

# Top KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Meters Audited", f"{len(audit_df):,}")
c2.metric("Tier 1 Critical Alerts", f"{(audit_df['Risk_Tier'] == 'Tier 1: Critical').sum():,}")
c3.metric("Tier 2 High Alerts", f"{(audit_df['Risk_Tier'] == 'Tier 2: High').sum():,}")
c4.metric("Decision Threshold", f"{meta['optimal_threshold']:.2f}")

# Tier Filter & Queue Table
st.sidebar.header("2. Filter Inspection Queue")
selected_tiers = st.sidebar.multiselect(
    "Risk Tiers",
    options=["Tier 1: Critical", "Tier 2: High", "Tier 3: Moderate", "Tier 4: Low"],
    default=["Tier 1: Critical", "Tier 2: High", "Tier 3: Moderate"],
)
filtered_df = audit_df[audit_df["Risk_Tier"].isin(selected_tiers)]

col_left, col_right = st.columns([1.4, 1])
with col_left:
    st.subheader("Prioritized Field Inspection Queue")
    st.dataframe(filtered_df.head(1000), height=380)
    st.caption(f"Showing top 1,000 prioritized rows for fast rendering. Download CSV below for all {len(audit_df):,} rows.")
    st.download_button(
        "Download Full Audit Report (CSV)",
        data=audit_df.to_csv(index=False).encode("utf-8"),
        file_name="electricity_theft_audit_report.csv",
        mime="text/csv",
    )

with col_right:
    st.subheader("Risk Tier Breakdown")
    tier_counts = audit_df["Risk_Tier"].value_counts().reset_index()
    tier_counts.columns = ["Risk_Tier", "Count"]
    fig_bar = px.bar(
        tier_counts,
        x="Risk_Tier",
        y="Count",
        color="Risk_Tier",
        color_discrete_map={
            "Tier 1: Critical": "#d62728",
            "Tier 2: High": "#ff7f0e",
            "Tier 3: Moderate": "#f1c40f",
            "Tier 4: Low": "#2ca02c",
        },
    )
    fig_bar.update_layout(showlegend=False, height=380)
    st.plotly_chart(fig_bar)

# Individual Consumer Deep-Dive
st.divider()
st.subheader("🔍 Individual Consumer Diagnostic & SHAP Explainability")
selected_meter = st.selectbox("Select Consumer Meter ID", options=audit_df["CONS_NO"].tolist()[:500])
orig_idx = int(np.where(np.asarray(ids) == selected_meter)[0][0])

m_col1, m_col2 = st.columns(2)
with m_col1:
    meter_series = daily_df.iloc[orig_idx]
    fig_line = px.line(
        x=list(range(1, len(meter_series) + 1)),
        y=meter_series.values,
        markers=True,
        labels={"x": "Day Index", "y": "Daily Consumption (kWh)"},
        title=f"Daily Load Profile — {selected_meter}",
    )
    st.plotly_chart(fig_line)

with m_col2:
    sv = explainer(X.iloc[[orig_idx]])
    fig_shap, ax = plt.subplots(figsize=(8, 4.5))
    shap.plots.waterfall(sv[0], max_display=10, show=False)
    plt.tight_layout()
    st.pyplot(fig_shap)
    plt.close(fig_shap)