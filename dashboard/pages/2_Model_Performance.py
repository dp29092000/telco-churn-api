import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide")

st.title("📈 Model Performance")

# Model Comparison Table
st.markdown("## Model Comparison")
comparison_df = pd.DataFrame({
    'Model': ['Logistic Regression', 'XGBoost Default', 'XGBoost Tuned (0.5)', 'XGBoost Tuned (0.6)'],
    'TP': [293, 239, 300, 269],
    'TN': [729, 811, 726, 829],
    'FP': [304, 222, 307, 204],
    'FN': [81, 135, 74, 105],
    'Recall %': [78, 64, 80, 72],
    'ROC-AUC': [0.83, 0.81, 0.84, 0.84],
    'PR-AUC': [0.62, 0.59, 0.65, 0.65]
})
st.dataframe(comparison_df, use_container_width=True)
st.divider()

# Final Model Metrics
st.markdown("## Final Model Metrics (XGBoost Tuned, Threshold 0.6)")
col1, col2, col3, col4 = st.columns(4)
col1.metric("ROC-AUC", "0.84")
col2.metric("PR-AUC", "0.65")
col3.metric("Recall", "72%")
col4.metric("Precision", "57%")
st.divider()

# Confusion Matrix
st.markdown("## Confusion Matrix")
cm = np.array([[829, 204], [105, 269]])
fig, ax = plt.subplots(figsize=(5,3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted No Churn', 'Predicted Churn'],
            yticklabels=['Actual No Churn', 'Actual Churn'], ax=ax)
plt.tight_layout()
st.pyplot(fig, use_container_width=True)
st.divider()

# Feature Importance
st.markdown("## Feature Importance")
fi_df = pd.DataFrame({
    'Feature': ['Contract', 'InternetService_Fiber optic', 'InternetService_No',
                'tenure', 'digital_savviness', 'StreamingTV', 'StreamingMovies',
                'PaymentMethod_Electronic check', 'MonthlyCharges', 'OnlineSecurity'],
    'Importance': [0.3167, 0.1439, 0.0711, 0.0553, 0.0428,
                   0.0313, 0.0292, 0.0280, 0.0279, 0.0258]
})
fig2, ax2 = plt.subplots(figsize=(10,6))
sns.barplot(data=fi_df, x='Importance', y='Feature', palette='viridis', ax=ax2)
ax2.set_title('Top 10 Feature Importances')
plt.tight_layout()
st.pyplot(fig2, use_container_width=True)
st.divider()