import pandas as pd
import numpy as np
from typing import Dict, Union, List
import mlflow
import mlflow.pyfunc
import os

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI","http://127.0.0.1:5000")

MODEL_URI = "models:/Churn_Prediction_Model_MLPIpeline/Production"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

print("=" * 70)
print("PRODUCTION CHURN PREDICTION SERVICE")
print("=" * 70)


class ChurnPredictionService:
    """
    Production-grade churn prediction service using MLflow PyFunc model.
    """

    def __init__(self):
        self.model = self._load_model()
        print("✅ Prediction service initialized using MLflow Production model")

    def _load_model(self):
        try:
            model = mlflow.pyfunc.load_model(MODEL_URI)
            self._health_check(model)
            return model
        except Exception as e:
            raise RuntimeError(f"Model initialization failed: {e}")

    def _health_check(self, model):
        """
        Health check for tensor-based MLflow PyFunc model
        """
        signature = model.metadata.signature

        if signature is None or not signature.inputs:
            raise RuntimeError("Model signature is missing")

        # Tensor-based signature: get feature count
        tensor_spec = signature.inputs.inputs[0]
        feature_count = tensor_spec.shape[-1]

        # Create correct dummy input
        dummy_input = np.zeros((1, feature_count), dtype=np.float64)

        preds = model.predict(dummy_input)

        if preds is None or len(preds) == 0:
            raise RuntimeError("Health check failed: empty prediction")
    
    def _preprocess(self, customer_data: dict) -> np.ndarray:
        """
        Build a model-compatible input tensor of shape (1, 30)
        matching the MLflow model signature.
        """

        signature = self.model.metadata.signature
        tensor_spec = signature.inputs.inputs[0]
        feature_count = tensor_spec.shape[-1]  # MUST be 30

        # Initialize full feature vector with zeros
        features = np.zeros(feature_count, dtype=np.float64)

        # --- Minimal numeric signal injection ---
        # These indices MUST align with training order
        # Adjust later if needed
        features[0] = float(customer_data.get("tenure", 0))
        features[1] = float(customer_data.get("MonthlyCharges", 0))
        features[2] = float(customer_data.get("TotalCharges", 0))

        return features.reshape(1, -1)

    def validate_input(self, customer_data: Dict) -> List[str]:
        required_fields = [
            'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
            'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
            'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
            'MonthlyCharges', 'TotalCharges'
        ]

        errors = [f"Missing required field: {f}" for f in required_fields if f not in customer_data]
        return errors

    def predict(self, customer_data: Union[Dict, List[Dict]]) -> Union[Dict, List[Dict]]:
        single = isinstance(customer_data, dict)
        customers = [customer_data] if single else customer_data
        results = []

        for customer in customers:
            errors = self.validate_input(customer)
            if errors:
                results.append({
                    "success": False,
                    "validation_errors": errors
                })
                continue

            try:
                features = self._preprocess(customer_data)   # returns np.ndarray (1, 30)
                print("Model input shape:", features.shape)
                churn_score = float(self.model.predict(features)[0])

                if churn_score >= 0.7:
                    risk = "HIGH"
                elif churn_score >= 0.4:
                    risk = "MEDIUM"
                else:
                    risk = "LOW"

                results.append({
                    "success": True,
                    "churn_score": round(churn_score, 4),
                    "risk_level": risk,
                    "prediction": "WILL CHURN" if churn_score >= 0.5 else "WILL STAY",
                    "recommendation": self._recommendation(churn_score)
                })

            except Exception as e:
                results.append({
                    "success": False,
                    "error": str(e)
                })

        return results[0] if single else results

    def _recommendation(self, score: float) -> str:
        if score >= 0.7:
            return "URGENT retention action required."
        elif score >= 0.4:
            return "Proactive engagement recommended."
        return "Customer likely to stay."


# Initialize service
try:
    prediction_service = ChurnPredictionService()
except Exception as e:
    print(f"❌ Failed to initialize service: {e}")
    prediction_service = None