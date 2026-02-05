import streamlit as st
import pandas as pd
import joblib

# Load trained pipeline model
model = joblib.load("medical_expense_best_model.pkl")

st.set_page_config(page_title="Medical Expense Prediction", page_icon="🏥")
st.title("🏥 Medical Expense Prediction")

st.write("Enter the details below to predict medical expenses.")

# ---------- User Inputs ----------
age = st.number_input("Age", min_value=0, max_value=100, value=30)
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
premium = st.number_input("Insurance Premium", min_value=0.0, value=1000.0)

gender = st.selectbox("Gender", ["male", "female"])
discount_eligibility = st.selectbox("Discount Eligibility", ["yes", "no"])

# IMPORTANT: must match training data exactly
region = st.selectbox(
    "Region",
    ["northwest", "northeast", "southwest", "southeast"]
)

# ---------- Prediction ----------
if st.button("Predict Medical Expense"):
    input_df = pd.DataFrame({
        "age": [age],
        "bmi": [bmi],
        "children": [children],
        "premium": [premium],
        "gender": [gender],
        "discount_eligibility": [discount_eligibility],
        "region": [region]
    })

    prediction = model.predict(input_df)

    st.success(f"💰 Estimated Medical Expense: ₹ {prediction[0]:,.2f}")


