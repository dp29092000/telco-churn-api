import pandas as pd
import numpy as np
from src.predict import predict_batch

df = pd.read_csv("batch_input.csv")
customer_ids = df['customerID']
df.drop(columns = 'customerID', inplace=True)

pred_proba, pred = predict_batch(df)

output_df = pd.DataFrame({
    'customerID': customer_ids,
    'churn_probability': pred_proba.round(3),
    'churn_prediction': pred
})

output_df.to_csv("batch_output.csv", index=False)
print(f"Batch scoring complete. {pred.sum()} customers flagged as high churn risk.")