import joblib
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "churn_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "feature_names.json")

_model = None
_scaler = None
_features = None


def load_artifacts():
    global _model, _scaler, _features
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        _scaler = joblib.load(SCALER_PATH)
        with open(FEATURES_PATH) as f:
            _features = json.load(f)


def predict(input_data: dict):
    load_artifacts()

    # 1. Initialize full feature vector with zeros
    row = {f: 0 for f in _features}

    # 2. Numeric & binary features (direct mapping)
    numeric_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SeniorCitizen",
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling",
    ]

    for f in numeric_features:
        row[f] = input_data[f]

    # 3. One-hot encoded categorical features
    # Format: ColumnName_Value
    categorical_mappings = {
        "MultipleLines": input_data.get("MultipleLines"),
        "InternetService": input_data.get("InternetService"),
        "Contract": input_data.get("Contract"),
        "PaymentMethod": input_data.get("PaymentMethod"),
    }

    for col, val in categorical_mappings.items():
        if val is None:
            continue

        feature_name = f"{col}_{val}"
        if feature_name in row:
            row[feature_name] = 1

    # 4. Create model input
    X = [row[f] for f in _features]
    X_scaled = _scaler.transform([X])

    prob = _model.predict_proba(X_scaled)[0][1]

    return {
        "churn_probability": round(float(prob), 3),
        "prediction": "Yes" if prob >= 0.5 else "No"
    }