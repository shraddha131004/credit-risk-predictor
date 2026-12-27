# Credit Risk & Loan Default Predictor

An end-to-end Machine Learning web application that predicts loan default probability and explains individual risk drivers in real time using **XGBoost**, **SHAP**, and **Streamlit**.

**Live Demo:** *(https://credit-risk-predictor-byewgdrry3rj2gavezkbqp.streamlit.app/)*

## Project Overview
This project builds a leakage-safe binary classification pipeline on the Kaggle **Credit Risk Dataset** (32,581 rows, ~21.8% default rate) to help assess whether a loan applicant is likely to repay or default.

### Key Highlights
- **Leakage-Safe Preprocessing:** Implemented `scikit-learn` `Pipeline` + `ColumnTransformer` to handle missing values (`SimpleImputer`), numerical scaling (`StandardScaler`), and categorical encoding (`OneHotEncoder`) strictly inside the train/test workflow.
- **Data Cleaning:** Removed unrealistic data-entry outliers (`person_age > 100`, `person_emp_length > 60`).
- **Imbalance Handling:** Used stratified splitting (`stratify=y`), `class_weight="balanced"` for Logistic Regression and Random Forest, and `scale_pos_weight` for XGBoost.
- **Explainable AI:** Integrated `shap.TreeExplainer` waterfall plots into the Streamlit UI so users can see exactly which features pushed an applicant's risk higher or lower.

## Model Comparison (Test Set: 6,515 Samples)

| Model | ROC-AUC | F1-Score (Default) | Recall (Default) | Precision (Default) |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.8636 | 0.6360 | 0.7579 | 0.55 |
| Random Forest | 0.9303 | 0.8092 | 0.7312 | 0.91 |
| **XGBoost (Selected)** | **0.9470** | **0.7983** | **0.7868** | **0.81** |

*XGBoost was selected for deployment because it achieved the highest overall ranking score (**0.9470 ROC-AUC**) and caught the most actual defaults (**78.68% Recall**), which is critical in credit risk where missed defaults are costlier than manual reviews.*

## Tech Stack
- **Language:** Python
- **Data & ML:** Pandas, NumPy, Scikit-learn, XGBoost, Joblib
- **Explainability & Visualization:** SHAP, Matplotlib
- **Web App:** Streamlit

## Project Structure
```text
credit-risk-predictor/
├── data/
│   └── credit_risk_dataset.csv
├── models/
│   └── credit_risk_pipeline.joblib
├── explore.py
├── train.py
├── app.py
├── requirements.txt
└── README.md
