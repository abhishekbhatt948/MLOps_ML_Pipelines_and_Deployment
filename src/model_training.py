import argparse
import os
import json
import yaml
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient


# ----------------------------
# Argument Parsing
# ----------------------------
parser = argparse.ArgumentParser(description="Churn Model Training Pipeline")
parser.add_argument("--input", required=True, help="Feature directory path")
parser.add_argument("--output", required=True, help="Model output directory")
parser.add_argument("--params", default="params.yaml", help="Params file")
args = parser.parse_args()

os.makedirs(args.output, exist_ok=True)
os.makedirs("reports", exist_ok=True)


# ----------------------------
# Load Params
# ----------------------------
with open(args.params, "r") as f:
    params = yaml.safe_load(f)

TEST_SIZE = params["training"]["test_size"]
RANDOM_STATE = params["training"]["random_state"]
MIN_ROC_AUC = params["evaluation"]["min_roc_auc"]


# ----------------------------
# Load Data
# ----------------------------
X = pd.read_csv(os.path.join(args.input, "X_features.csv"))
y = pd.read_csv(os.path.join(args.input, "y_target.csv")).squeeze()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ----------------------------
# MLflow Setup
# ----------------------------
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Churn_Prediction_Training")

client = MlflowClient()

best_score = -1
best_model = None
best_run_id = None


# ----------------------------
# 1. Gradient Boosting Baseline
# ----------------------------
with mlflow.start_run(run_name="gb_baseline"):
    gb = GradientBoostingClassifier(random_state=RANDOM_STATE)
    gb.fit(X_train_scaled, y_train)

    preds = gb.predict_proba(X_test_scaled)[:, 1]
    roc_auc = roc_auc_score(y_test, preds)

    mlflow.log_params({"model": "GradientBoosting"})
    mlflow.log_metric("roc_auc", roc_auc)

    signature = infer_signature(X_train_scaled, gb.predict(X_train_scaled))
    mlflow.sklearn.log_model(gb, "model", signature=signature)

    if roc_auc > best_score:
        best_score = roc_auc
        best_model = gb
        best_run_id = mlflow.active_run().info.run_id


# ----------------------------
# 2. Random Forest Baseline
# ----------------------------
with mlflow.start_run(run_name="rf_baseline"):
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train_scaled, y_train)

    preds = rf.predict_proba(X_test_scaled)[:, 1]
    roc_auc = roc_auc_score(y_test, preds)

    mlflow.log_params({"model": "RandomForest_baseline"})
    mlflow.log_metric("roc_auc", roc_auc)

    signature = infer_signature(X_train_scaled, rf.predict(X_train_scaled))
    mlflow.sklearn.log_model(rf, "model", signature=signature)

    if roc_auc > best_score:
        best_score = roc_auc
        best_model = rf
        best_run_id = mlflow.active_run().info.run_id


# ----------------------------
# 3. Random Forest Tuned
# ----------------------------
if params["rf_tuning"]["enable"]:
    with mlflow.start_run(run_name="rf_tuned"):
        rf = RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        grid = GridSearchCV(
            rf,
            param_grid=params["rf_tuning"]["param_grid"],
            cv=params["rf_tuning"]["cv"],
            scoring="roc_auc",
            n_jobs=-1
        )

        grid.fit(X_train_scaled, y_train)
        best_rf = grid.best_estimator_

        preds = best_rf.predict_proba(X_test_scaled)[:, 1]
        roc_auc = roc_auc_score(y_test, preds)

        mlflow.log_params(grid.best_params_)
        mlflow.log_metric("roc_auc", roc_auc)

        signature = infer_signature(X_train_scaled, best_rf.predict(X_train_scaled))
        mlflow.sklearn.log_model(best_rf, "model", signature=signature)

        if roc_auc > best_score:
            best_score = roc_auc
            best_model = best_rf
            best_run_id = mlflow.active_run().info.run_id


# ----------------------------
# Model Gate
# ----------------------------
if best_score < MIN_ROC_AUC:
    raise RuntimeError(
        f"Model rejected: ROC-AUC {best_score:.4f} < {MIN_ROC_AUC}"
    )


# ----------------------------
# Promotion
# ----------------------------
model_uri = f"runs:/{best_run_id}/model"
model_name = "churn_prediction_model"

result = mlflow.register_model(model_uri, model_name)

client.transition_model_version_stage(
    name=model_name,
    version=result.version,
    stage="Production",
    archive_existing_versions=True
)


# ----------------------------
# Persist Final Artifacts (DVC OUTPUT)
# ----------------------------
joblib.dump(best_model, os.path.join(args.output, "churn_model.pkl"))
joblib.dump(scaler, os.path.join(args.output, "scaler.pkl"))

with open(os.path.join(args.output, "feature_names.json"), "w") as f:
    json.dump(X.columns.tolist(), f)


# ----------------------------
# Metrics for DVC
# ----------------------------
with open("reports/metrics.json", "w") as f:
    json.dump({"roc_auc": best_score}, f)


print("=" * 70)
print("✅ TRAINING COMPLETE")
print(f"Best ROC-AUC: {best_score:.4f}")
print("Model promoted to MLflow Production")
print("=" * 70)
