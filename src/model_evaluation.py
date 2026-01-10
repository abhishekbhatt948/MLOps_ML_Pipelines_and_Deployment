import json
import sys
from model_training import y_true, y_pred
from fastapi import params
from sklearn.metrics import roc_auc_score

# Read promoted model
with open("models/promoted_model.json", "r") as f:
    promoted_model = json.load(f)

# validate metrics thresholds

# Calculate ROC-AUC score (replace y_true and y_pred with your actual data)
roc_auc = roc_auc_score(y_true, y_pred)

if roc_auc < params["evaluation"]["min_roc_auc"]:
    raise RuntimeError("Model rejected: ROC-AUC below threshold")

with open("reports/metrics.json", "w") as f:
    json.dump({"roc_auc": roc_auc}, f)