import joblib
import json
import numpy as np

MODEL_PATH = "models/churn_model.pkl"
SCALER_PATH = "models/scaler.pkl"
FEATURES_PATH = "models/feature_names.json"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(FEATURES_PATH) as f:
    feature_names = json.load(f)

def predict(input_data: dict):
    X = [input_data[f] for f in feature_names]
    X_scaled = scaler.transform([X])
    prob = model.predict_proba(X_scaled)[0][1]
    return {
        "churn_probability": round(float(prob), 3),
        "prediction": "Yes" if prob >= 0.5 else "No"
    }