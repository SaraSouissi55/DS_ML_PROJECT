import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical Charges Predictor",
    page_icon="",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600&family=Source+Sans+3:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'Source Sans 3', sans-serif; }
    h1, h2, h3 { font-family: 'Playfair Display', serif; }
    .stApp { background-color: #f7f6f3; }

    [data-testid="stSidebar"] { background-color: #1c2b3a; }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] div,
    [data-testid="stSidebar"] span { color: #cdd5dc !important; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #edf0f2 !important;
        font-family: 'Playfair Display', serif !important;
    }

    [data-testid="metric-container"] {
        background: white;
        border-radius: 8px;
        padding: 18px 22px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.07);
        border-top: 3px solid #2c5f8a;
    }

    .result-card {
        background: #1c2b3a;
        color: white;
        border-radius: 10px;
        padding: 36px 32px;
        text-align: center;
    }
    .result-card .label {
        font-size: 0.75rem;
        letter-spacing: 2.5px;
        text-transform: uppercase;
        color: #7a96aa;
        margin-bottom: 10px;
    }
    .result-card .amount {
        font-family: 'Playfair Display', serif;
        font-size: 3rem;
        font-weight: 600;
        color: #e8f0f7;
        line-height: 1;
    }
    .result-card .sub {
        margin-top: 14px;
        font-size: 0.8rem;
        color: #7a96aa;
    }

    .badge {
        display: inline-block;
        border-radius: 4px;
        padding: 3px 12px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-top: 16px;
    }
    .badge-low    { background: #d6eadf; color: #1d5c35; }
    .badge-medium { background: #fdf0d5; color: #7d4e00; }
    .badge-high   { background: #faddda; color: #7d1e1e; }

    .factor-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 0;
        border-bottom: 1px solid #ececea;
        font-size: 0.92rem;
    }
    .factor-row:last-child { border-bottom: none; }
    .factor-name { color: #444; font-weight: 500; }
    .factor-pos  { color: #c0392b; font-weight: 600; }
    .factor-neg  { color: #1d6b3e; font-weight: 600; }

    .section-card {
        background: white;
        border-radius: 8px;
        padding: 24px 26px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }

    hr { border: none; border-top: 1px solid #e5e3df; margin: 28px 0; }
</style>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load('saved_model/lr_model.pkl')
    scaler = joblib.load('saved_model/scaler.pkl')
    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


def predict(age, bmi, children, smoker_val):
    sample = pd.DataFrame({'age': [age], 'bmi': [bmi], 'children': [children]})
    scaled = scaler.transform(sample)
    X = np.hstack([scaled, [[smoker_val]]])
    return float(model.predict(X)[0])


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Patient Profile")
    st.markdown("---")
    age      = st.slider("Age",        18, 64, 35)
    bmi      = st.slider("BMI",        15.0, 54.0, 27.5, step=0.1,
                         help="Body Mass Index (kg/m²)")
    children = st.slider("Dependants", 0, 5, 1)
    smoker   = st.radio("Smoker status", ["No", "Yes"], horizontal=True)
    st.markdown("---")
    st.markdown("**Model information**")
    st.markdown(
        "Linear Regression — 4 selected features  \n"
        "R² = 0.80 · RMSE = \\$5,993  \n"
        "Train set: 1,070 obs · Test set: 268 obs"
    )
    st.markdown("---")
    st.caption("Master ISI — Machine Learning")

smoker_val = 1 if smoker == "Yes" else 0


# ── MAIN ─────────────────────────────────────────────────────────────────────
if not model_loaded:
    st.error("Model files not found. Run the notebook (Section 9) to generate `saved_model/`.")
    st.stop()

st.markdown("# Medical Charges Predictor")
st.markdown("Estimate individual annual insurance charges based on patient characteristics.")
st.markdown("---")

predicted = predict(age, bmi, children, smoker_val)

if predicted < 8000:
    risk_label, risk_class = "Low Risk", "badge-low"
elif predicted < 20000:
    risk_label, risk_class = "Moderate Risk", "badge-medium"
else:
    risk_label, risk_class = "High Risk", "badge-high"

col_pred, col_gap, col_factors = st.columns([1.1, 0.08, 1.4])

with col_pred:
    st.markdown(f"""
    <div class="result-card">
        <div class="label">Predicted Annual Charges</div>
        <div class="amount">${predicted:,.0f}</div>
        <div><span class="badge {risk_class}">{risk_label}</span></div>
        <div class="sub">Based on age, BMI, dependants, smoker status</div>
    </div>
    """, unsafe_allow_html=True)

with col_factors:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("**Factor Contributions**")
    st.caption("Estimated impact of each feature on the predicted charge")

    coefs = model.coef_
    intercept = model.intercept_
    scaled_vals = scaler.transform([[age, bmi, children]])[0]

    contributions = {
        "Age":           coefs[0] * scaled_vals[0],
        "BMI":           coefs[1] * scaled_vals[1],
        "Dependants":    coefs[2] * scaled_vals[2],
        "Smoker status": coefs[3] * smoker_val,
    }

    rows_html = ""
    for name, val in contributions.items():
        sign = "+" if val >= 0 else "-"
        css  = "factor-pos" if val >= 0 else "factor-neg"
        rows_html += f"""
        <div class="factor-row">
            <span class="factor-name">{name}</span>
            <span class="{css}">{sign}${abs(val):,.0f}</span>
        </div>"""

    base_html = f"""
    <div class="factor-row" style="border-top:1px solid #e5e3df; margin-top:8px; padding-top:12px;">
        <span class="factor-name" style="color:#aaa; font-size:0.85rem;">Base (intercept)</span>
        <span style="color:#aaa; font-size:0.85rem;">${intercept:,.0f}</span>
    </div>"""

    st.markdown(rows_html + base_html, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ── SCENARIO COMPARISON ───────────────────────────────────────────────────────
st.markdown("### Scenario Comparison")
st.caption("Impact of potential profile changes on predicted charges.")

col1, col2, col3 = st.columns(3)

with col1:
    pred_ns = predict(age, bmi, children, 0)
    if smoker_val == 1:
        st.metric("If non-smoker", f"${pred_ns:,.0f}",
                  delta=f"-${predicted - pred_ns:,.0f}", delta_color="inverse")
    else:
        st.metric("Smoker status", f"${pred_ns:,.0f}", delta="Non-smoker", delta_color="off")

with col2:
    target_bmi = 24.9 if bmi > 24.9 else bmi
    pred_bmi = predict(age, target_bmi, children, smoker_val)
    if bmi > 24.9:
        st.metric("At healthy BMI (24.9)", f"${pred_bmi:,.0f}",
                  delta=f"-${predicted - pred_bmi:,.0f}", delta_color="inverse")
    else:
        st.metric("BMI", f"${pred_bmi:,.0f}", delta="Already in healthy range", delta_color="off")

with col3:
    pred_10 = predict(min(age + 10, 64), bmi, children, smoker_val)
    st.metric("In 10 years", f"${pred_10:,.0f}",
              delta=f"+${pred_10 - predicted:,.0f}", delta_color="inverse")

st.markdown("---")
st.caption("Model: Linear Regression · Features: age, bmi, children, smoker · R² = 0.80 · Master ISI")