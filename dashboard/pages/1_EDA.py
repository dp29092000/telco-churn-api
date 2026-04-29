import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(url)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(subset=['TotalCharges'], inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")
st.title("📊 Exploratory Data Analysis")
st.markdown("## Target Variable Distribution")
fig, axes = plt.subplots(1,2,figsize = (10,5))
sns.countplot(x='Churn', data = df, ax = axes[0], hue='Churn', legend=False, palette = 'husl')
plt.xlabel('No Churn(0) vs Churn(1)')
plt.ylabel('Count')
for p in axes[0].patches:
  axes[0].annotate(f'{p.get_height():.0f}',
  (p.get_x() + p.get_width()/2, p.get_height()),
  va = 'bottom', ha = 'center')

target_counts = df['Churn'].value_counts()
axes[1].pie(target_counts,
        labels = ['No Churn', 'Churn'],
        autopct = '%1.1f%%',
        colors = ['steelblue', 'salmon'],
        explode = (0,0.05),
        startangle = 90
        )
plt.suptitle('Target Variable Distribution', fontsize=18)
plt.tight_layout()
st.pyplot(fig,use_container_width=True)
st.divider()

st.markdown("## Distribution of Numerical Features")
num_cols = ['tenure','MonthlyCharges', 'TotalCharges']
fig, axes = plt.subplots(1,3,figsize = (15,5))
axes = axes.flatten()

for i,col in enumerate(num_cols):
  axes[i].hist(df[col],bins=30, color = 'steelblue',edgecolor='white')
  axes[i].axvline(df[col].mean(),color='red',linestyle='--',label='Mean')
  axes[i].axvline(df[col].median(),color='green',linestyle='--',label='Median')
  axes[i].set_title(col)
  axes[i].legend()

plt.suptitle('Distribution of Numerical Features', fontsize=18)
plt.tight_layout()
st.pyplot(fig,use_container_width=True)
st.divider()


st.markdown("## Churn Rate by Categorical Features")
cat_cols = ['SeniorCitizen', 'InternetService','Contract','PaymentMethod']
fig, axes = plt.subplots(2,2,figsize = (15,10))
axes = axes.flatten()
for i,col in enumerate(cat_cols):
  churn_rate = df.groupby(col)['Churn'].mean()*100
  colors = ['darkgray','orchid','royalblue']
  churn_rate.plot(kind='bar', ax = axes[i], color = colors[i%3],edgecolor = 'white')
  axes[i].set_title(f'Churn Rate by {col}')
  axes[i].set_ylabel('Churn Rate %')
  axes[i].set_xlabel(col)
  axes[i].tick_params(axis='x', rotation=0)

plt.suptitle('Churn Rate by Categorical Features', fontsize=18)
plt.tight_layout()
st.pyplot(fig,use_container_width=True)
st.divider()
