import pandas as pd
import numpy as np
import joblib
from src.preprocess import input_transformer
import shap

loaded_model = joblib.load('models/xgboost_churn.pkl')

def predict_churn(customer_df):
    model_input = input_transformer(customer_df)
    pred_proba = loaded_model.predict_proba(model_input)[:,1]
    pred = (pred_proba>=0.6).astype(int)
    explainer = shap.TreeExplainer(loaded_model)
    shap_values = explainer.shap_values(model_input)
    shap_dict = dict(zip(model_input.columns, shap_values[0].tolist()))
    return pred_proba, pred, shap_dict

def predict_batch(batch_df):
    model_input = input_transformer(batch_df)
    pred_proba = loaded_model.predict_proba(model_input)[:,1]
    pred = (pred_proba >= 0.6).astype(int)
    return pred_proba, pred