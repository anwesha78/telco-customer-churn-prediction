"""
Project B - Customer Churn Prediction & Retention Dashboard
Step 3: Model Training, Comparison & Risk Scoring
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv("telco_cleaned.csv")

# ---- Prepare features ----
drop_cols = ["customerID", "Churn", "Churn_Flag", "Tenure Group"]
X = df.drop(columns=drop_cols)
y = df["Churn_Flag"]

# Encode all text/boolean columns to numbers for the model
for col in X.columns:
    if X[col].dtype in ("object", "str", "bool"):
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Logistic Regression needs scaled features; Random Forest doesn't
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# class_weight="balanced" tells both models to pay more attention to the
# minority class (churners, 26.5% of data) instead of just predicting "stayed" for everyone
log_reg = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
log_reg.fit(X_train_scaled, y_train)

rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
rf.fit(X_train, y_train)

def evaluate(name, y_true, preds, probs):
    print(f"{name}")
    print(f"  Accuracy:  {accuracy_score(y_true, preds):.3f}")
    print(f"  Precision: {precision_score(y_true, preds):.3f}")
    print(f"  Recall:    {recall_score(y_true, preds):.3f}")
    print(f"  F1:        {f1_score(y_true, preds):.3f}")
    print(f"  ROC-AUC:   {roc_auc_score(y_true, probs):.3f}")

print("=" * 50)
evaluate("Logistic Regression", y_test, log_reg.predict(X_test_scaled),
          log_reg.predict_proba(X_test_scaled)[:, 1])
print()
evaluate("Random Forest", y_test, rf.predict(X_test), rf.predict_proba(X_test)[:, 1])
print("=" * 50)

# ---- Feature importance (business-readable) ----
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features driving churn (Random Forest):")
print(importances.head(10).round(3))
importances.head(10).to_csv("feature_importance.csv", header=["Importance"])

# ---- Score EVERY customer with a churn risk probability (for the dashboard) ----
risk_scores = rf.predict_proba(X)[:, 1]

output = df[["customerID", "Contract", "InternetService", "tenure",
             "MonthlyCharges", "TotalCharges", "Churn"]].copy()
output["Churn_Risk_Score"] = risk_scores
output["Risk_Tier"] = pd.cut(
    risk_scores, bins=[0, 0.3, 0.6, 1.0],
    labels=["Low", "Medium", "High"]
)

high_risk = output[output["Risk_Tier"] == "High"]
print(f"\nHigh-risk customers: {len(high_risk):,}")
print(f"Monthly revenue at risk from high-risk customers: "
      f"${high_risk['MonthlyCharges'].sum():,.0f}")

output.to_csv("churn_predictions.csv", index=False)
print("\nSaved churn_predictions.csv (customer-level risk scores) for the dashboard.")