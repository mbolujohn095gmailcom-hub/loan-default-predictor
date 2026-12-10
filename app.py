import joblib
import pandas as pd
import streamlit as st

# 1. Load model and exact column order
bundle = joblib.load("loan_default_model.pkl")
model = bundle["model"]
feature_cols = bundle["columns"]

st.title("🏦 Loan Default Risk Predictor")
st.write("Enter applicant details below to evaluate loan default probability.")

# 2. Categorical inputs (matching your exact dataset categories)
employment_type = st.selectbox(
    "Employment Type", ["salaried", "self_employed", "freelance", "retired"]
)
home_ownership = st.selectbox("Home Ownership", ["rent", "mortgage", "own"])
loan_purpose = st.selectbox(
    "Loan Purpose",
    ["debt_consolidation", "business", "medical", "home_improvement", "auto"],
)

# 3. Numeric inputs (automatically generated for every numeric feature)
dummy_prefixes = ("employment_type_", "home_ownership_", "loan_purpose_")
numeric_cols = [c for c in feature_cols if not c.startswith(dummy_prefixes)]

user_inputs = {}
for col in numeric_cols:
    label = col.replace("_", " ").title()
    if "age" in col:
        user_inputs[col] = st.slider(label, 18, 75, 35)
    elif "income" in col:
        user_inputs[col] = st.number_input(label, 0.0, 1000000.0, 50000.0)
    elif "credit" in col:
        user_inputs[col] = st.slider(label, 300, 850, 680)
    elif "debt" in col:
        user_inputs[col] = st.slider(label, 0.0, 1.0, 0.25)
    elif "amount" in col:
        user_inputs[col] = st.number_input(label, 500.0, 500000.0, 15000.0)
    elif "term" in col:
        user_inputs[col] = st.selectbox(label, [12, 24, 36, 48, 60], index=2)
    else:
        user_inputs[col] = st.number_input(label, 0, 50, 0)

# Build exact feature row matching training columns
row = {col: 0 for col in feature_cols}
row.update(user_inputs)

for dummy_col in [
    f"employment_type_{employment_type}",
    f"home_ownership_{home_ownership}",
    f"loan_purpose_{loan_purpose}",
]:
    if dummy_col in row:
        row[dummy_col] = 1

input_df = pd.DataFrame([row])[feature_cols]

#  Predict Default Risk
if st.button("Predict Default Risk"):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1] * 100

    if pred == 1:
        st.error(f"⚠️ High Risk of Default (Default Probability: **{prob:.1f}%**)")
    else:
        st.success(f"✅ Low Risk / Likely to Repay (Default Probability: **{prob:.1f}%**)")
