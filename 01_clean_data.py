"""
Project B - Customer Churn Prediction & Retention Dashboard
Step 1: Data Cleaning & Feature Engineering

Dataset: Telco Customer Churn (IBM sample data, 7,043 customers)
"""

import pandas as pd
import numpy as np

df = pd.read_csv("telco_churn.csv")
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# ---- Data quality checks ----
print(f"\nDuplicate rows: {df.duplicated().sum()}")
print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

# ---- Fix TotalCharges: stored as text, blank for brand-new customers (tenure=0) ----
blank_charges = df[pd.to_numeric(df["TotalCharges"], errors="coerce").isnull()]
print(f"\nRows with non-numeric TotalCharges: {len(blank_charges)} "
      f"(all have tenure=0: {(blank_charges['tenure']==0).all()})")

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
# These are new customers who haven't been billed yet — 0 is the correct fill, not a missing value
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# ---- Convert target to binary for modeling ----
df["Churn_Flag"] = (df["Churn"] == "Yes").astype(int)

print(f"\nChurn rate: {df['Churn_Flag'].mean()*100:.1f}% "
      f"({df['Churn_Flag'].sum()} churned / {len(df)} total)")

# ---- Feature engineering ----
# Tenure groups — easier to read in dashboards than raw month counts
df["Tenure Group"] = pd.cut(
    df["tenure"], bins=[-1, 6, 12, 24, 48, 72],
    labels=["0-6 months", "7-12 months", "1-2 years", "2-4 years", "4-6 years"]
)

# Whether customer has ANY add-on service (security, backup, protection, support)
addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
df["Has_AddOns"] = df[addon_cols].apply(lambda row: (row == "Yes").any(), axis=1)

df.to_csv("telco_cleaned.csv", index=False)
print(f"\nSaved cleaned dataset: {df.shape[0]} rows, {df.shape[1]} columns -> telco_cleaned.csv")