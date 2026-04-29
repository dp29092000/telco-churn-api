import pandas as pd
import numpy as np

def input_transformer(customer_df):
    df = customer_df.copy()
    cols_to_fix = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
               'TechSupport', 'StreamingTV', 'StreamingMovies']
    df[cols_to_fix] = df[cols_to_fix].replace('No internet service', 'No')
    df['MultipleLines'] = df['MultipleLines'].replace('No phone service', 'No')
    yes_no_cols = ['Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaperlessBilling']
    for col in yes_no_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})
    df['Contract'] = df['Contract'].map({'Month-to-month':0, 'One year':1, 'Two year':2})
    df['AvgMonthlyCharges'] = df['TotalCharges']/df['tenure']
    df.drop('TotalCharges', axis=1, inplace=True)
    df['gender_Male'] = (df['gender'] == 'Male').astype(int)
    df['InternetService_Fiber optic'] = (df['InternetService'] == 'Fiber optic').astype(int)
    df['InternetService_No'] = (df['InternetService'] == 'No').astype(int)
    df['PaymentMethod_Credit card (automatic)'] = (df['PaymentMethod'] == 'Credit card (automatic)').astype(int)
    df['PaymentMethod_Electronic check'] = (df['PaymentMethod'] == 'Electronic check').astype(int)
    df['PaymentMethod_Mailed check'] = (df['PaymentMethod'] == 'Mailed check').astype(int)
    df.drop(columns=['gender', 'InternetService', 'PaymentMethod'], inplace=True)
    df['vulnerability_score'] = df['SeniorCitizen']+ (1-df['Partner']) + (1-df['Dependents'])
    df['digital_savviness'] = df['PaperlessBilling'] + df['PaymentMethod_Electronic check']
    df['service_adoption_rate'] = df['OnlineSecurity'] + df['OnlineBackup'] + df['DeviceProtection'] + df['TechSupport'] + df['StreamingTV'] + df['StreamingMovies']
    expected_cols = ['SeniorCitizen', 'Partner', 'Dependents', 'tenure', 'PhoneService', 
                 'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 
                 'PaperlessBilling', 'MonthlyCharges', 'AvgMonthlyCharges', 'gender_Male', 
                 'InternetService_Fiber optic', 'InternetService_No', 
                 'PaymentMethod_Credit card (automatic)', 'PaymentMethod_Electronic check', 
                 'PaymentMethod_Mailed check', 'vulnerability_score', 'digital_savviness', 
                 'service_adoption_rate']
    df = df[expected_cols]
    return df
