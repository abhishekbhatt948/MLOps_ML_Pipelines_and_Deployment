from fastapi import FastAPI
from predictor import predict

app = FastAPI(title="Churn Prediction API")

@app.post("/predict")
def churn_prediction(payload: dict):
    return predict(payload)