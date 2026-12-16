# Flask backend: loads the saved model and returns predictions as JSON
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

# load the saved model once, when the server starts
MODEL_PATH = Path(__file__).parent / "diabetes_model.pkl"
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# the 8 columns the model was trained on (same names as the dataset)
COLUMNS = ["gender", "age", "hypertension", "heart_disease",
           "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"]


@app.route("/")
def home():
    return jsonify({"message": "Diabetes prediction API is running"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    # 1) check the input
    if data is None:
        return jsonify({"error": "Send the patient data as JSON"}), 400

    missing = [col for col in COLUMNS if col not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    # 2) make a one-row table in the same column order as training
    patient = pd.DataFrame([data])[COLUMNS]

    # 3) predict
    try:
        prediction = int(model.predict(patient)[0])
        chance = float(model.predict_proba(patient)[0][1])
    except Exception as error:
        return jsonify({"error": str(error)}), 500

    return jsonify({"prediction": prediction, "chance": round(chance * 100, 1)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)

# to run this - & "C:\Users\sbdsa\anaconda3\python.exe" backend\app.py