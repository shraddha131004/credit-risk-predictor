import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

# 1. Page config
st.set_page_config(
    page_title="Credit Risk Predictor",
    page_icon="💳",
    layout="wide",
)

# 2. Load the trained pipeline once (cached so the app stays fast)
@st.cache_resource
def load_pipeline():
    return joblib.load("models/credit_risk_pipeline.joblib")


pipeline = load_pipeline()
preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]


@st.cache_resource
def load_explainer(_xgb_model):
    return shap.TreeExplainer(_xgb_model)


explainer = load_explainer(model)

# 3. Title & intro
st.title("💳 Credit Risk & Loan Default Predictor")
st.markdown(
    "Enter applicant details below to estimate **loan default probability** using "
    "our trained **XGBoost** pipeline (`0.9470` ROC-AUC) and inspect **why** the "
    "model made its decision using **SHAP** explainability."
)

st.divider()

# 4. Input form organized into two clean columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Applicant Profile")
    person_age = st.number_input("Age (years)", min_value=18, max_value=100, value=28)
    person_income = st.number_input(
        "Annual Income ($)", min_value=4000, max_value=500000, value=60000, step=1000
    )
    person_home_ownership = st.selectbox(
        "Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"]
    )
    person_emp_length = st.number_input(
        "Employment Length (years)", min_value=0.0, max_value=50.0, value=4.0, step=0.5
    )
    cb_person_default_on_file = st.selectbox(
        "Historical Default on File?", ["N", "Y"]
    )
    cb_person_cred_hist_length = st.number_input(
        "Credit History Length (years)", min_value=0, max_value=40, value=5
    )

with col2:
    st.subheader("Loan Details")
    loan_intent = st.selectbox(
        "Loan Intent",
        [
            "EDUCATION",
            "MEDICAL",
            "VENTURE",
            "PERSONAL",
            "DEBTCONSOLIDATION",
            "HOMEIMPROVEMENT",
        ],
    )
    loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
    loan_amnt = st.number_input(
        "Loan Amount ($)", min_value=500, max_value=100000, value=10000, step=500
    )
    loan_int_rate = st.slider(
        "Interest Rate (%)", min_value=5.0, max_value=25.0, value=11.0, step=0.1
    )

    # Automatically compute loan_percent_income so the user can't make a math mistake
    loan_percent_income = round(loan_amnt / person_income, 4)
    st.info(f"**Loan-to-Income Ratio:** {loan_percent_income:.2%}")

st.divider()

# 5. Predict & explain when button is clicked
if st.button("Predict Default Risk", type="primary", use_container_width=True):
    # Build a 1-row DataFrame matching the EXACT column names from training
    input_df = pd.DataFrame(
        [
            {
                "person_age": person_age,
                "person_income": person_income,
                "person_home_ownership": person_home_ownership,
                "person_emp_length": person_emp_length,
                "loan_intent": loan_intent,
                "loan_grade": loan_grade,
                "loan_amnt": loan_amnt,
                "loan_int_rate": loan_int_rate,
                "loan_percent_income": loan_percent_income,
                "cb_person_default_on_file": cb_person_default_on_file,
                "cb_person_cred_hist_length": cb_person_cred_hist_length,
            }
        ]
    )

    # Get default probability (class 1)
    default_prob = float(pipeline.predict_proba(input_df)[0][1])

    # Display result metric & risk tier
    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric("Predicted Default Probability", f"{default_prob:.1%}")
        if default_prob < 0.30:
            st.success("🟢 **Low Risk** — Likely to repay")
        elif default_prob < 0.60:
            st.warning("🟡 **Medium Risk** — Manual review recommended")
        else:
            st.error("🔴 **High Risk** — Strong chance of default")

    # Compute & plot SHAP explanation
    with res_col2:
        st.subheader("Why did the model make this prediction?")
        X_transformed = preprocessor.transform(input_df)
        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()

        feature_names = preprocessor.get_feature_names_out()
        # Clean prefixes like "num__" and "cat__" for prettier chart labels
        clean_names = [
            name.replace("num__", "").replace("cat__", "") for name in feature_names
        ]

        shap_values = explainer(X_transformed)
        shap_explanation = shap.Explanation(
            values=shap_values.values[0],
            base_values=shap_values.base_values[0],
            data=X_transformed[0],
            feature_names=clean_names,
        )

        fig, ax = plt.subplots(figsize=(8, 4.5))
        shap.plots.waterfall(shap_explanation, max_display=10, show=False)
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "**How to read this chart:** Red bars push the risk score **higher** "
            "(toward default); blue bars push it **lower** (toward repayment)."
        )
