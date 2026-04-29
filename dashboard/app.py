import streamlit as st

st.set_page_config(
    page_title="Telco Churn Risk Scoring",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Telco Churn Risk Scoring")

st.markdown("## About This Project")
st.write("This project predicts whether a telecom customer is likely to churn using machine learning, enabling proactive retention strategies.")
st.divider()
st.markdown("## Dataset")
st.markdown("""
- **Source**: IBM Telco Customer Churn Dataset
- **Size**: 7,032 customers
- **Features**: 20 input features including demographics, services, contract type, and billing
- **Class Split**: 73.4% No Churn, 26.6% Churn
""")
st.divider()
st.markdown("## Model")
st.markdown("""
- **Algorithm**: XGBoost (tuned via RandomizedSearchCV)
- **Threshold**: 0.6 (optimized via Precision-Recall curve)
- **Key Metrics**: ROC-AUC 0.84, Recall 0.72, Precision 0.57
""")
st.divider()
st.info("👈 Use the sidebar to explore EDA, Model Performance, and Predictions.")