import streamlit as st
import requests
import os
import math

# Config
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

st.set_page_config(
    page_title="Customer Churn Risk Analyzer",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS overhaul
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)

css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
with open(css_path, "r") as f:
    css_content = f.read()

st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


# Hero Banner 
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">Customer Churn Risk Analyzer</div>
    <div class="hero-subtitle">
        Predict the likelihood of a customer leaving your telecom service using machine learning.
    </div>
</div>
""", unsafe_allow_html=True)


# Form
with st.form("churn_form"):

    # Demographics
    st.markdown('<div class="form-section">Demographics</div>', unsafe_allow_html=True)
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        gender = st.selectbox("Gender", ["Male", "Female"])
    with d2:
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    with d3:
        partner = st.selectbox("Partner", ["Yes", "No"])
    with d4:
        dependents = st.selectbox("Dependents", ["Yes", "No"])

    # Account
    st.markdown('<div class="form-section">Account Information</div>', unsafe_allow_html=True)
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=1)
    with a2:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    with a3:
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    with a4:
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)",
        ])

    # Services
    st.markdown('<div class="form-section">Subscribed Services</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    with s1:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    with s2:
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    with s3:
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    # Financials
    st.markdown('<div class="form-section">Financial Details</div>', unsafe_allow_html=True)
    f1, f2 = st.columns(2)
    with f1:
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0, format="%.2f")
    with f2:
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=50.0, format="%.2f")

    submitted = st.form_submit_button("Predict Churn Risk")


# Prediction
if submitted:
    payload = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    with st.spinner("Analyzing customer profile ..."):
        try:
            resp = requests.post(API_URL, json=payload, timeout=10)
            if resp.status_code != 200:
                st.error(f"API returned status {resp.status_code}: {resp.text}")
                st.stop()
            body = resp.json()
            if not body.get("success"):
                st.error("Unexpected response from the prediction API.")
                st.stop()
            prob = body["data"]["churn_probability"]
            pred = body["data"]["prediction"]
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach the backend API. Make sure FastAPI is running on port 8000.")
            st.stop()
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
            st.stop()

    # result UI
    is_high = pred == 1
    risk = "high" if is_high else "low"
    label = "HIGH RISK" if is_high else "LOW RISK"
    desc = "This customer is likely to churn." if is_high else "This customer is likely to stay."
    pct_str = f"{prob:.1%}"
    pct_num = round(prob * 100, 1)

    # SVG donut chart
    radius = 54
    circumference = 2 * math.pi * radius
    filled = circumference * prob
    remaining = circumference - filled
    stroke_color = "#dc2626" if is_high else "#059669"
    track_color = "#fee2e2" if is_high else "#d1fae5"

    donut_svg = f"""
<div class="donut-container">
  <svg width="140" height="140" viewBox="0 0 140 140">
    <circle cx="70" cy="70" r="{radius}" fill="none"
            stroke="{track_color}" stroke-width="12"/>
    <circle cx="70" cy="70" r="{radius}" fill="none"
            stroke="{stroke_color}" stroke-width="12"
            stroke-dasharray="{filled:.1f} {remaining:.1f}"
            stroke-dashoffset="{circumference * 0.25:.1f}"
            stroke-linecap="round"
            style="transition: stroke-dasharray 1.2s ease;"/>
    <text x="70" y="66" text-anchor="middle"
          font-family="Inter, sans-serif" font-size="22"
          font-weight="800" fill="{stroke_color}">{pct_num:.0f}%</text>
    <text x="70" y="84" text-anchor="middle"
          font-family="Inter, sans-serif" font-size="10"
          font-weight="600" fill="#94a3b8">CHURN</text>
  </svg>
</div>
"""

    st.markdown("")
    left, right = st.columns([1, 2])

    with left:
        st.markdown(f"""
<div class="churn-result {risk}">
<div class="badge">{label}</div>
{donut_svg}
<div class="subtitle">{desc}</div>
</div>
""", unsafe_allow_html=True)

    with right:
        st.markdown(f"""
<div class="breakdown {risk}">
<div class="breakdown-title">Prediction Breakdown</div>

<div class="breakdown-row">
<span class="breakdown-key">Churn Probability</span>
<span class="breakdown-val">{pct_str}</span>
</div>
<div class="gauge-outer">
<div class="gauge-inner {risk}" style="width:{pct_num}%;"></div>
</div>

<div class="breakdown-row">
<span class="breakdown-key">Risk Classification</span>
<span class="breakdown-val">{label}</span>
</div>
<div class="breakdown-row">
<span class="breakdown-key">Contract Type</span>
<span class="breakdown-val">{contract}</span>
</div>
<div class="breakdown-row">
<span class="breakdown-key">Monthly Charges</span>
<span class="breakdown-val">${monthly_charges:.2f}</span>
</div>
<div class="breakdown-row">
<span class="breakdown-key">Total Charges</span>
<span class="breakdown-val">${total_charges:.2f}</span>
</div>
<div class="breakdown-row">
<span class="breakdown-key">Tenure</span>
<span class="breakdown-val">{tenure} months</span>
</div>
</div>
""", unsafe_allow_html=True)

    # Recommendation
    if is_high:
        st.markdown("""
<div class="reco-box high">
<strong>Action recommended</strong> &mdash;
Consider offering a loyalty discount, contract upgrade, or personalized
retention outreach to reduce churn risk for this customer.
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div class="reco-box low">
<strong>No immediate action needed</strong> &mdash;
This customer shows strong retention signals. Continue monitoring
engagement metrics periodically.
</div>
""", unsafe_allow_html=True)
