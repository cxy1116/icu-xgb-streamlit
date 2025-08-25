
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import joblib

MODEL_DIR = (Path(__file__).parent / "outputs_py").resolve()
PIPELINE_PATH = MODEL_DIR / "xgb_pipeline.pkl"
FEATURES_JSON = MODEL_DIR / "feature_names.json"
METRICS_TEST = MODEL_DIR / "metrics_test.csv"

# Fallback feature order (overridden by feature_names.json if present)
VARS_FALLBACK = [
    "age","liver_disease","aki","sepsis","potassium_max","cr_max","bun_max",
    "hr_max","rr_max","spo2_min","mv","vasopressor","antibiotic",
    "antiarrhythmic","diuretic","sedative"
]

@st.cache_resource(show_spinner=False)
def load_artifacts():
    if not PIPELINE_PATH.exists():
        st.error(f"Model file not found: {PIPELINE_PATH}")
        st.stop()
    pipe = joblib.load(PIPELINE_PATH)

    if FEATURES_JSON.exists():
        with open(FEATURES_JSON, "r", encoding="utf-8") as f:
            vars_list = json.load(f)
    else:
        vars_list = VARS_FALLBACK

    thr = 0.5
    test_auc = None
    if METRICS_TEST.exists():
        try:
            m = pd.read_csv(METRICS_TEST)
            if "Threshold(Youden)" in m.columns and pd.notna(m["Threshold(Youden)"].iloc[0]):
                thr = float(m["Threshold(Youden)"].iloc[0])
            if "AUC" in m.columns and pd.notna(m["AUC"].iloc[0]):
                test_auc = float(m["AUC"].iloc[0])
        except Exception:
            pass

    return pipe, vars_list, thr, test_auc

def predict_one(pipe, vars_list, sample_dict):
    """Ensure feature order matches training; return mortality probability."""
    x = pd.DataFrame([sample_dict], columns=vars_list)
    prob = float(pipe.predict_proba(x)[:, 1][0])
    return prob

st.set_page_config(page_title="ICU Mortality Prediction (XGB)", page_icon="🩺", layout="wide")

st.markdown(
    """
    <style>
      .main .block-container {padding-top: 2rem; padding-bottom: 2rem;}
      .badge {background:#eef2ff; color:#4338ca; padding:.25rem .5rem; border-radius:.5rem; font-weight:600;}
      .result-card {border:1px solid #e5e7eb; border-radius:14px; padding:1rem 1.25rem; background:#fafafa;}
      .result-value {font-size:2.2rem; font-weight:900; margin:.25rem 0 .25rem;}
      .result-sub {color:#6b7280; font-size:.95rem; margin-top:0;}
      .risk-chip {display:inline-block; padding:.25rem .6rem; border-radius:999px; font-weight:700;}
      .risk-high {background:#fee2e2; color:#b91c1c;}
      .risk-low {background:#dcfce7; color:#166534;}
      footer {visibility:hidden;}
    </style>
    """,
    unsafe_allow_html=True
)

st.title("ICU Mortality Prediction — XGBoost ")
pipe, VARS, THR_YOUDEN, TEST_AUC = load_artifacts()
# Fixed threshold (no sidebar): use Youden from test metrics or 0.5 fallback
thr_custom = float(THR_YOUDEN)

st.subheader("Patient Input")

defaults = {
    "age": 65,
    "liver_disease": 0,
    "aki": 0,
    "sepsis": 1,
    "potassium_max": 4.3,
    "cr_max": 1.6,
    "bun_max": 28.0,
    "hr_max": 110.0,
    "rr_max": 24.0,
    "spo2_min": 92.0,
    "mv": 0,
    "vasopressor": 0,
    "antibiotic": 1,
    "antiarrhythmic": 0,
    "diuretic": 0,
    "sedative": 0,
}

col1, col2, col3 = st.columns(3)
with col1:
    age = st.number_input("age (years)", min_value=0, max_value=120, value=defaults["age"], step=1)
    liver_disease = st.selectbox("liver_disease (0/1)", [0,1], index=defaults["liver_disease"])
    aki = st.selectbox("aki (0/1)", [0,1], index=defaults["aki"])
    sepsis = st.selectbox("sepsis (0/1)", [0,1], index=defaults["sepsis"])
    potassium_max = st.number_input("potassium_max (mmol/L)", min_value=0.0, max_value=10.0, value=float(defaults["potassium_max"]), step=0.1)

with col2:
    cr_max = st.number_input("cr_max (mg/dL)", min_value=0.0, max_value=25.0, value=float(defaults["cr_max"]), step=0.1)
    bun_max = st.number_input("bun_max (mg/dL)", min_value=0.0, max_value=300.0, value=float(defaults["bun_max"]), step=1.0)
    hr_max = st.number_input("hr_max (bpm)", min_value=20.0, max_value=250.0, value=float(defaults["hr_max"]), step=1.0)
    rr_max = st.number_input("rr_max (breaths/min)", min_value=5.0, max_value=100.0, value=float(defaults["rr_max"]), step=1.0)
    spo2_min = st.number_input("spo2_min (%)", min_value=40.0, max_value=100.0, value=float(defaults["spo2_min"]), step=1.0)

with col3:
    mv = st.selectbox("mv (0/1)", [0,1], index=defaults["mv"])
    vasopressor = st.selectbox("vasopressor (0/1)", [0,1], index=defaults["vasopressor"])
    antibiotic = st.selectbox("antibiotic (0/1)", [0,1], index=defaults["antibiotic"])
    antiarrhythmic = st.selectbox("antiarrhythmic (0/1)", [0,1], index=defaults["antiarrhythmic"])
    diuretic = st.selectbox("diuretic (0/1)", [0,1], index=defaults["diuretic"])
    sedative = st.selectbox("sedative (0/1)", [0,1], index=defaults["sedative"])

user_input = {
    "age": int(age),
    "liver_disease": int(liver_disease),
    "aki": int(aki),
    "sepsis": int(sepsis),
    "potassium_max": float(potassium_max),
    "cr_max": float(cr_max),
    "bun_max": float(bun_max),
    "hr_max": float(hr_max),
    "rr_max": float(rr_max),
    "spo2_min": float(spo2_min),
    "mv": int(mv),
    "vasopressor": int(vasopressor),
    "antibiotic": int(antibiotic),
    "antiarrhythmic": int(antiarrhythmic),
    "diuretic": int(diuretic),
    "sedative": int(sedative),
}

# Field checks
missing = [v for v in VARS if v not in user_input]
extra   = [k for k in user_input.keys() if k not in VARS]
if missing:
    st.error(f"Missing features: {missing}")
if extra:
    st.warning(f"Unused fields: {extra}")

# Predict button
if st.button("Predict mortality risk", type="primary"):
    prob = predict_one(pipe, VARS, user_input)
    risk_pct = prob * 100.0
    is_high = prob >= thr_custom
    label_class = "risk-high" if is_high else "risk-low"
    label_text = "High risk" if is_high else "Low risk"

    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-value">Predicted mortality: {risk_pct:.2f}%</div>
          <p class="result-sub">
            Threshold {thr_custom:.3f} → <span class="risk-chip {label_class}">{label_text}</span>
          </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.progress(min(1.0, max(0.0, prob)))

st.divider()

st.subheader("Batch Prediction (CSV)")
st.caption("CSV must contain the following columns (order does not matter): " + ", ".join(VARS))

up = st.file_uploader("Upload CSV", type=["csv"])
if up is not None:
    try:
        df = pd.read_csv(up)
        miss_cols = [c for c in VARS if c not in df.columns]
        if miss_cols:
            st.error("Missing columns: " + ", ".join(miss_cols))
        else:
            X = df[VARS].copy()
            probs = pipe.predict_proba(X)[:, 1]
            out = df.copy()
            out["pred_prob"] = probs
            out["pred_label"] = (probs >= thr_custom).astype(int)

            st.success(f"Predictions completed for {len(out)} rows.")
            st.dataframe(out.head(30))
            csv_bytes = out.to_csv(index=False).encode("utf-8-sig")
            st.download_button("Download predictions CSV", data=csv_bytes, file_name="predictions.csv", mime="text/csv")
    except Exception as e:
        st.exception(e)

st.divider()
