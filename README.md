# Customer Churn Prediction & Retention Analysis

End-to-end churn analytics project: cleaned and analyzed 7,000+ telecom customer records, trained and compared two classification models, scored every customer with a churn risk probability, and published an interactive Tableau dashboard translating the findings into a retention recommendation.

**Live Dashboard:** https://public.tableau.com/app/profile/anwesha.sahoo/viz/CustomerChurnPredictionRetentionDashboard

## Overview

Customer churn is one of the costliest problems in subscription and telecom businesses — acquiring a new customer is far more expensive than retaining one. This project analyzes the IBM Telco Customer Churn dataset (7,043 customers) to answer the questions a retention team would actually ask:

1. Which customers are most likely to churn, and why?
2. How much revenue is currently at risk?
3. Where should retention efforts be focused first?

## Key Findings

- **Contract type is the single biggest churn driver.** Month-to-month customers churn at **42.5%**, compared to just **11.3%** for one-year and **3.5%** for two-year contracts — a roughly 12x difference between the extremes.
- **Fiber optic customers churn more than DSL** (41.9% vs. 19.0%), suggesting a possible pricing or service-quality issue worth investigating.
- **Over half of all churn (52.9%) happens within a customer's first 6 months** — the highest-risk window is right after signup, not gradually over time.
- **1,682 customers are currently flagged high-risk**, representing approximately **$127,000/month** in revenue at stake.

**Recommendation:** Prioritize retention outreach for month-to-month customers within their first 6 months, and consider incentivizing upgrades to 1–2 year contracts (e.g., discounted pricing or bundled perks) to reduce the churn gap between contract types.

## Model Comparison

Two classification models were trained and compared to predict churn:

| Metric    | Logistic Regression | Random Forest |
|-----------|:---:|:---:|
| Accuracy  | 74.2% | 78.0% |
| Precision | 50.9% | 61.2% |
| Recall    | 78.6% | 46.8% |
| F1-Score  | 61.8% | 53.0% |
| ROC-AUC   | 0.840 | 0.821 |

**Why both models matter:** Logistic Regression catches more actual churners (78.6% recall) but flags more false positives, while Random Forest is more precise (61.2%) but misses more churners. For a retention campaign, missing an at-risk customer is usually costlier than a false alarm, so recall is the more business-relevant metric here — though the final risk-scoring uses Random Forest for its higher precision, avoiding an oversized (and expensive) outreach list.

**Top features driving churn (Random Forest feature importance):** Total Charges, Monthly Charges, Tenure, Contract Type, Tech Support, Payment Method, Online Security.

## Tech Stack

- **Python:** Pandas, NumPy — data cleaning and feature engineering
- **Scikit-learn:** Logistic Regression, Random Forest — churn classification and risk scoring
- **Tableau Public:** interactive dashboard

## Pipeline

1. **`01_clean_data.py`** — loads raw data, fixes the `TotalCharges` column (stored as text with blanks for new customers), converts churn to a binary flag, and engineers Tenure Group and Has Add-Ons features.
2. **`02_eda.py`** — exploratory analysis: churn rate by contract, internet service, tenure group, and add-on status; overall revenue lost to churn.
3. **`03_model.py`** — trains and compares Logistic Regression and Random Forest (with class balancing to handle the 26.5% churn rate), extracts feature importance, and scores every customer with a churn risk probability and risk tier (Low/Medium/High) for the dashboard.
4. **Tableau dashboard** — churn risk by contract type, high-risk customer count, risk by tenure, and a written insight/recommendation panel, published to Tableau Public.

## Dataset

Source: IBM Telco Customer Churn (sample dataset), 7,043 customers, 21 original columns.

## Repository Structure

```
├── 01_clean_data.py           # Cleaning & feature engineering
├── 02_eda.py                  # Exploratory data analysis
├── 03_model.py                # Model training, comparison & risk scoring
├── telco_churn.csv            # Raw dataset
├── telco_cleaned.csv          # Cleaned dataset (output of step 1)
├── churn_segments.csv         # Segment-level churn summary (output of step 2)
├── feature_importance.csv     # Top churn drivers (output of step 3)
├── churn_predictions.csv      # Customer-level risk scores (output of step 3)
└── README.md
```
<img width="1025" height="692" alt="image" src="https://github.com/user-attachments/assets/5c516835-96db-482e-b782-5688505d29b9" />

## Author

Anwesha Sahoo — [LinkedIn/GitHub link]
