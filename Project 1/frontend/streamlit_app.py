# Streamlit frontend: the form the user sees. It sends the data to the Flask backend.
import requests
import streamlit as st

API_URL = "http://127.0.0.1:5000/predict"      # address of the Flask backend

st.set_page_config(page_title="Diabetes Risk Prediction", page_icon="🩺")
st.title("🩺 Diabetes Risk Prediction")
st.write("Fill in the patient details and click **Predict**.")

# ---------- the form ----------
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    age = st.number_input("Age (years)", min_value=0.0, max_value=120.0, value=40.0, step=1.0)
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
    smoking_history = st.selectbox("Smoking history",
                                   ["never", "former", "current", "not current", "ever", "No Info"])

with col2:
    hypertension = st.selectbox("Hypertension", ["No", "Yes"])
    heart_disease = st.selectbox("Heart disease", ["No", "Yes"])
    hba1c = st.number_input("HbA1c level", min_value=3.0, max_value=15.0, value=5.5, step=0.1)
    glucose = st.number_input("Blood glucose level", min_value=50, max_value=500, value=100, step=1)

# ---------- here, it will send to Flask and show the answer ----------
if st.button("Predict"):
    patient = {
        "gender": gender,
        "age": age,
        "hypertension": 1 if hypertension == "Yes" else 0,
        "heart_disease": 1 if heart_disease == "Yes" else 0,
        "smoking_history": smoking_history,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose,
    }

    try:
        response = requests.post(API_URL, json=patient, timeout=10)
        result = response.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the Flask backend,Start app.py first, then try again.")
    else:
        if response.status_code == 200:
            if result["prediction"] == 1:
                st.error("⚠️ The model predicts: DIABETES (high risk)")
            else:
                st.success(" ✅  The model predicts: NO diabetes (low risk)")
            st.metric("Diabetes score from the model", f"{result['chance']} %")
            st.progress(int(result["chance"]))
        else:
            st.error(f"Backend error: {result.get('error')}")

    st.caption("Demo only, not medical advice.")

# to run this -  & "C:\Users\sbdsa\anaconda3\python.exe" -m streamlit run frontend\streamlit_app.py