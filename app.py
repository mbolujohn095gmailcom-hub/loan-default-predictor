import joblib
import pandas as pd
import streamlit as st

# 1. Load your trained model
model = joblib.load("insurance_model.pkl")

st.title("🏥 Medical Insurance Cost Predictor")
st.write(
    "Enter patient details below to estimate annual medical insurance charges."
)

# 2. Create interactive user inputs
age = st.slider("Age", 18, 65, 30)
bmi = st.number_input("BMI (Body Mass Index)", 15.0, 55.0, 25.0)
children = st.selectbox("Number of Children", [0, 1, 2, 3, 4, 5])
sex = st.radio("Sex", ["male", "female"])
smoker = st.radio("Smoker?", ["yes", "no"])
region = st.selectbox(
    "Region", ["northeast", "northwest", "southeast", "southwest"]
)

# 3. Format inputs to match the exact 8 columns your model expects
input_data = pd.DataFrame([{
    "age": age,
    "bmi": bmi,
    "children": children,
    "sex_male": 1 if sex == "male" else 0,
    "smoker_yes": 1 if smoker == "yes" else 0,
    "region_northwest": 1 if region == "northwest" else 0,
    "region_southeast": 1 if region == "southeast" else 0,
    "region_southwest": 1 if region == "southwest" else 0,
}])

# 4. Predict when the button is clicked
if st.button("Predict Medical Charges"):
  prediction = model.predict(input_data)[0]
  st.success(f"Estimated Annual Charges: **${prediction:,.2f}**")
