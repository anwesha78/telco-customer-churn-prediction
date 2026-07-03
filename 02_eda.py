"""
Project B - Customer Churn Prediction & Retention Dashboard
Step 2: Exploratory Data Analysis
"""

import pandas as pd

df = pd.read_csv("telco_cleaned.csv")

print("=" * 60)
print("1. OVERALL CHURN SNAPSHOT")
print("=" * 60)
print(f"Total customers: {len(df):,}")
print(f"Churned: {df['Churn_Flag'].sum():,} ({df['Churn_Flag'].mean()*100:.1f}%)")
print(f"Monthly revenue currently lost to churn: "
      f"${df[df['Churn_Flag']==1]['MonthlyCharges'].sum():,.0f}")

print("\n" + "=" * 60)
print("2. CHURN RATE BY CONTRACT TYPE (biggest driver)")
print("=" * 60)
print(df.groupby("Contract")["Churn_Flag"].agg(
    Customers="count", Churn_Rate="mean"
).round(3).sort_values("Churn_Rate", ascending=False))

print("\n" + "=" * 60)
print("3. CHURN RATE BY INTERNET SERVICE TYPE")
print("=" * 60)
print(df.groupby("InternetService")["Churn_Flag"].agg(
    Customers="count", Churn_Rate="mean"
).round(3).sort_values("Churn_Rate", ascending=False))

print("\n" + "=" * 60)
print("4. CHURN RATE BY TENURE GROUP (when do customers leave)")
print("=" * 60)
print(df.groupby("Tenure Group", observed=True)["Churn_Flag"].agg(
    Customers="count", Churn_Rate="mean"
).round(3))

print("\n" + "=" * 60)
print("5. DOES HAVING ADD-ON SERVICES REDUCE CHURN?")
print("=" * 60)
print(df.groupby("Has_AddOns")["Churn_Flag"].agg(
    Customers="count", Churn_Rate="mean"
).round(3))

print("\n" + "=" * 60)
print("6. PRICING: CHURNED VS RETAINED CUSTOMERS")
print("=" * 60)
print(df.groupby("Churn")["MonthlyCharges"].agg(["mean", "median"]).round(2))

segment_summary = df.groupby(["Contract", "InternetService"])["Churn_Flag"].agg(
    Customers="count", Churn_Rate="mean"
).round(3).reset_index()
segment_summary.to_csv("churn_segments.csv", index=False)
print("\nSaved churn_segments.csv for the dashboard.")