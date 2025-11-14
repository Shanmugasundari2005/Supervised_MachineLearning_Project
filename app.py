import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Page setup
st.set_page_config(page_title="💼 Employee Attrition Prediction", page_icon="💼")
st.title("💼 Employee Attrition Prediction App")
st.write("Use this app to predict whether an employee is likely to leave the company.")

# Load model and encoder
try:
    model = joblib.load("svc_model.pkl")
    st.success("✅ Model loaded successfully.")
except:
    model = None
    st.error("❌ Model file not found. Please check svc_model.pkl")

try:
    label_encoder = joblib.load("label_encoder.pkl")
except:
    label_encoder = None
    st.warning("⚠️ Encoder file not found. Using default value for Job Role.")

# --- These features must match exactly what was used during model training ---
model_features = list(model.feature_names_in_) if model else []

# --- UI ---
st.header("📋 Enter Employee Details")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 60, 30)
    distance = st.slider("Distance From Home (km)", 1, 30, 5)
    monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=30000, value=5000)
    years_at_company = st.slider("Years at Company", 0, 40, 5)
    job_level = st.slider("Job Level (1-Low → 5-High)", 1, 5, 2)

with col2:
    job_role = st.selectbox("Job Role", [
        'Sales Executive', 'Research Scientist', 'Laboratory Technician',
        'Manufacturing Director', 'Healthcare Representative',
        'Manager', 'Sales Representative', 'Human Resources', 'Research Director'
    ])
    overtime = st.selectbox("OverTime", ['Yes', 'No'])
    job_satisfaction = st.slider("Job Satisfaction (1-Low → 4-High)", 1, 4, 3)
    env_satisfaction = st.slider("Environment Satisfaction (1-Low → 4-High)", 1, 4, 3)
    work_life = st.slider("Work-Life Balance (1-Poor → 4-Great)", 1, 4, 3)

# --- Encode job role ---
if label_encoder is not None:
    try:
        job_role_encoded = label_encoder.transform([job_role])[0]
    except:
        st.warning("⚠️ Job Role not found in encoder. Using default 0.")
        job_role_encoded = 0
else:
    job_role_encoded = 0

# --- Build dataframe ---
input_data = pd.DataFrame({
    'Age': [age],
    'DistanceFromHome': [distance],
    'JobRole': [job_role_encoded],
    'MonthlyIncome': [monthly_income],
    'YearsAtCompany': [years_at_company],
    'EnvironmentSatisfaction': [env_satisfaction],
    'JobLevel': [job_level],
    'JobSatisfaction': [job_satisfaction],
    'OverTime': [1 if overtime == 'Yes' else 0],
    'WorkLifeBalance': [work_life]
})

# --- Reorder columns to match model training ---
if model_features:
    input_data = input_data.reindex(columns=model_features, fill_value=0)

# --- Prediction Logic ---
if st.button("🔍 Predict Attrition"):
    if model is None:
        st.error("⚠️ Please ensure svc_model.pkl is available.")
    else:
        try:
            # Custom salary rule
            if monthly_income < 5000:
                st.error("🚨 Employee is **likely to leave** (Low Salary Alert).")
            else:
                prediction = model.predict(input_data)[0]
                if prediction == 1:
                    st.error("🚨 Employee is **likely to leave** the company.")
                else:
                    st.success("✅ Employee is **likely to stay** in the company.")
        except Exception as e:
            st.warning(f"⚠️ Prediction failed: {e}")
