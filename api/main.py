from pydantic import BaseModel
from fastapi import FastAPI
from src.predict import predict_churn
import pandas as pd
app = FastAPI()
class CustomerInput(BaseModel):
    gender: str
    Partner: str 
    Dependents: str 
    PhoneService: str 
    MultipleLines: str 
    InternetService: str 
    OnlineSecurity: str 
    OnlineBackup: str 
    DeviceProtection: str 
    TechSupport: str 
    StreamingTV: str 
    StreamingMovies: str 
    Contract: str 
    PaperlessBilling: str 
    PaymentMethod: str
    SeniorCitizen: int 
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
@app.post("/predict")
async def prediction(cinp: CustomerInput):
    cinp_dict = cinp.model_dump()
    cinp_df = pd.DataFrame([cinp_dict])
    a, b, c = predict_churn(cinp_df)
    return {
    "churn_probability": round(float(a[0]), 3),
    "churn_prediction": int(b[0]),
    "shap_values": c
    }
