# 📡 Telco Churn Risk Scoring API

An end-to-end machine learning project that predicts customer churn for a telecom company. The project features a tuned XGBoost model served via a FastAPI REST API, an interactive Streamlit dashboard with SHAP explainability, and a batch scoring pipeline.

---

## 🏗️ Architecture

```
Streamlit Dashboard (Streamlit Cloud)
        ↓  HTTP POST Request
FastAPI REST API (Render)
        ↓  calls
predict.py → preprocess.py → XGBoost Model
        ↓  returns
JSON Response (probability + prediction + SHAP values)
```

---

## 🛠️ Tech Stack

- **Model**: XGBoost, Scikit-learn
- **Explainability**: SHAP
- **API**: FastAPI, Uvicorn
- **Dashboard**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Deployment**: Render (API), Streamlit Cloud (Dashboard)

---

## 📁 Project Structure

```
telco-churn-api/
├── notebooks/eda_and_training.ipynb  
├── src/
│   ├── preprocess.py                 
│   ├── predict.py                    
│   └── scheduler.py                  
├── api/
│   └── main.py                       
├── dashboard/
│   ├── app.py                        
│   └── pages/
│       ├── 1_EDA.py
│       ├── 2_Model_Performance.py
│       └── 3_Predict.py
├── models/
│   └── xgboost_churn.pkl
└── requirements.txt
```

---

## 🚀 How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/dp29092000/telco-churn-api
cd telco-churn-api
```

**2. Create and activate virtual environment**
```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Start FastAPI server**
```bash
uvicorn api.main:app --reload
```

**5. Start Streamlit dashboard** (new terminal)
```bash
streamlit run dashboard/app.py
```

---

## 🌐 Live Deployment

| Service | URL |
|---|---|
| FastAPI API | https://telco-churn-api-ya83.onrender.com |
| Streamlit Dashboard | *https://telco-churn-api-amejggatmeyvgn82j4z5sr.streamlit.app/* |
| API Docs | https://telco-churn-api-ya83.onrender.com/docs |

---

## 📊 Model Performance

| Model | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| Logistic Regression (Baseline) | 0.83 | 0.78 | 0.49 | 0.60 |
| XGBoost Default | 0.81 | 0.64 | 0.52 | 0.57 |
| XGBoost Tuned (threshold 0.5) | 0.84 | 0.80 | 0.49 | 0.61 |
| **XGBoost Tuned (threshold 0.6)** | **0.84** | **0.72** | **0.57** | **0.64** |

---

## 🔮 API Usage

**Endpoint**: `POST /predict`

**Request**:
```json
{
  "gender": "Female",
  "Partner": "No",
  "Dependents": "No",
  "SeniorCitizen": 1,
  "tenure": 3,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.5,
  "TotalCharges": 256.5
}
```

**Response**:
```json
{
  "churn_probability": 0.869,
  "churn_prediction": 1
}
```

---

## ⚙️ Batch Scoring

To run batch predictions on multiple customers:

```bash
python -m src.scheduler
```

Input: `batch_input.csv` (19 feature columns + customerID)  
Output: `batch_output.csv` (customerID, churn_probability, churn_prediction)

---

## 👤 Author

**Prasanna D**  
B.Tech, IIT Gandhinagar (2022)
Incoming MS Applied Machine Learning — University of Maryland, Fall 2026