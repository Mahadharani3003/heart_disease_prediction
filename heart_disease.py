import streamlit as st
import pickle
import numpy as np

# Load Model
with open("knn_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load Scaler
with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# Title
st.title("❤️ Heart Disease Prediction using KNN")

st.write("Enter the patient's details below.")

# Input Fields
age = st.number_input("Age", min_value=1, max_value=100, value=50)

sex = st.selectbox("Sex", ("Male", "Female"))
sex = 1 if sex == "Male" else 0

cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])

trestbps = st.number_input("Resting Blood Pressure", value=120)

chol = st.number_input("Serum Cholesterol", value=200)

fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])

restecg = st.selectbox("Resting ECG", [0, 1, 2])

thalach = st.number_input("Maximum Heart Rate", value=150)

exang = st.selectbox("Exercise Induced Angina", [0, 1])

oldpeak = st.number_input("Oldpeak", value=1.0)

slope = st.selectbox("Slope", [0, 1, 2])

ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])

thal = st.selectbox("Thal", [0, 1, 2, 3])

# Prediction
if st.button("Predict"):

    data = np.array([[age, sex, cp, trestbps, chol, fbs,
                      restecg, thalach, exang, oldpeak,
                      slope, ca, thal]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("⚠️ The patient has Heart Disease.")
    else:
        st.success("✅ The patient does NOT have Heart Disease.")