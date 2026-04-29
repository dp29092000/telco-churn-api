import pandas as pd
import numpy as np
import joblib
from src.preprocess import input_transformer

loaded_model = joblib.load('models/xgboost_churn.pkl')

def predict_churn(customer_df):
    model_input = input_transformer(customer_df)
    pred_proba = loaded_model.predict_proba(model_input)[:,1]
    pred = (pred_proba>=0.6).astype(int)
    return pred_proba, pred