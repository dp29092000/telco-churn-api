import streamlit as st
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt

st.set_page_config(page_title="Predict", page_icon="🔮", layout="wide")
st.title("🔮 Churn Predictor")
st.markdown("---")

st.subheader("Enter Customer Details")
col1, col2, col3 = st.columns(3)
with col1:
    gender = st.selectbox("Gender", options=['Male', 'Female'])
    Partner = st.selectbox("Partner", options=['Yes', 'No'])
    Dependents = st.selectbox("Dependents", options=['Yes', 'No'])
    SeniorCitizen = st.selectbox("Senior Citizen", options=[0, 1])
    PhoneService = st.selectbox("Phone Service", options=['Yes', 'No'])
    MultipleLines = st.selectbox("Multiple Lines", options=['Yes', 'No', 'No phone service'])
    InternetService = st.selectbox("Internet Service", options=['DSL', 'Fiber optic', 'No'])

with col2:
    OnlineSecurity = st.selectbox("Online Security", options=['Yes', 'No', 'No internet service'])
    OnlineBackup = st.selectbox("Online Backup", options=['Yes', 'No', 'No internet service'])
    DeviceProtection = st.selectbox("Device Protection", options=['Yes', 'No', 'No internet service'])
    TechSupport = st.selectbox("Tech Support", options=['Yes', 'No', 'No internet service'])
    StreamingTV = st.selectbox("Streaming TV", options=['Yes', 'No', 'No internet service'])
    StreamingMovies = st.selectbox("Streaming Movies", options=['Yes', 'No', 'No internet service'])
    Contract = st.selectbox("Contract", options=['Month-to-month', 'One year', 'Two year'])

with col3:
    PaperlessBilling = st.selectbox("Paperless Billing", options=['Yes', 'No'])
    PaymentMethod = st.selectbox("Payment Method", options=['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
    tenure = st.slider("Tenure (months)", min_value=1, max_value=72, value=12)
    MonthlyCharges = st.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=65.0, step=0.5)
    TotalCharges = st.slider("Total Charges ($)", min_value=18.0, max_value=8700.0, value=1000.0, step=10.0)
st.markdown("---")

if st.button("Predict Churn", type="primary"):       
    customer_dict = {
        'gender': gender,
        'Partner': Partner,
        'Dependents': Dependents, 
        'PhoneService': PhoneService, 
        'MultipleLines': MultipleLines, 
        'InternetService': InternetService, 
        'OnlineSecurity': OnlineSecurity, 
        'OnlineBackup': OnlineBackup, 
        'DeviceProtection': DeviceProtection, 
        'TechSupport': TechSupport, 
        'StreamingTV': StreamingTV, 
        'StreamingMovies': StreamingMovies, 
        'Contract': Contract, 
        'PaperlessBilling': PaperlessBilling, 
        'PaymentMethod': PaymentMethod,
        'SeniorCitizen': SeniorCitizen,
        'tenure': tenure,
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges
    }
    try:
        response = requests.post("https://telco-churn-api-ya83.onrender.com/predict", json=customer_dict)
        #response = requests.post("http://127.0.0.1:8000/predict", json=customer_dict)
        result = response.json()
        prob = result['churn_probability']
        pred = result['churn_prediction']
        st.markdown("---")
        if pred == 1:
            st.error(f"⚠️ High Churn Risk — Probability: {prob:.1%}")
        else:
            st.success(f"✅ Low Churn Risk — Probability: {prob:.1%}")
        
        shap_values = result['shap_values']
        shap_df = pd.DataFrame(list(shap_values.items()), columns=['Feature', 'SHAP Value'])
        shap_df['Absolute'] = shap_df['SHAP Value'].abs()
        shap_df = shap_df.sort_values('Absolute', ascending=False).head(10)
        shap_df = shap_df.sort_values('SHAP Value')
        
        colors = ['#ff4444' if x > 0 else '#00cc44' for x in shap_df['SHAP Value']]

        fig, ax = plt.subplots(figsize=(8,6))
        ax.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors)
        ax.axvline(x=0, color='white', linewidth=0.8)
        ax.set_xlabel('SHAP Value')
        ax.set_title('Top 10 Features Influencing This Prediction')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

    except:
        st.warning("⚠️ Could not connect to prediction API. Make sure FastAPI is running.")