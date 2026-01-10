import argparse
import os
import pandas as pd
import numpy as np

print("=" * 70)
print("CATEGORICAL FEATURE ENCODING & FINAL DATA PREPARATION")
print("=" * 70)

# ----------------------------
# Argument Parsing
# ----------------------------
parser = argparse.ArgumentParser(description="Feature Engineering Stage")
parser.add_argument("--input", required=True, help="Validated data directory")
parser.add_argument("--output", required=True, help="Feature output directory")
args = parser.parse_args()

os.makedirs(args.output, exist_ok=True)

# ----------------------------
# Load Validated Data
# ----------------------------
input_file = os.path.join(args.input, "churn_customer_validated.csv")
df_clean = pd.read_csv(input_file)

df_model = df_clean.copy()

# Drop non-feature columns
df_model = df_model.drop(["customerID", "TenureGroup"], axis=1, errors="ignore")

print("\n1. Encoding Strategy:")
print("-" * 70)

# ----------------------------
# Binary Encoding
# ----------------------------
binary_features = {
    "gender": {"Male": 1, "Female": 0},
    "Partner": {"Yes": 1, "No": 0},
    "Dependents": {"Yes": 1, "No": 0},
    "PhoneService": {"Yes": 1, "No": 0},
    "PaperlessBilling": {"Yes": 1, "No": 0},
    "Churn": {"Yes": 1, "No": 0},
}

print("\nBinary Features (Label Encoding):")
for feature, mapping in binary_features.items():
    df_model[feature] = df_model[feature].map(mapping)
    print(f"  • {feature}: {mapping}")

# ----------------------------
# One-Hot Encoding
# ----------------------------
multi_cat_features = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

print("\nMulti-Category Features (One-Hot Encoding):")
for feature in multi_cat_features:
    print(f"  • {feature}: {df_clean[feature].nunique()} categories")

df_encoded = pd.get_dummies(
    df_model,
    columns=multi_cat_features,
    drop_first=True,
    dtype=int
)

# ----------------------------
# Split Features / Target
# ----------------------------
X_features = df_encoded.drop("Churn", axis=1)
y_target = df_encoded["Churn"]

# ----------------------------
# Save Outputs (MANDATORY FOR DVC)
# ----------------------------
X_path = os.path.join(args.output, "X_features.csv")
y_path = os.path.join(args.output, "y_target.csv")

X_features.to_csv(X_path, index=False)
y_target.to_csv(y_path, index=False)

# ----------------------------
# Logging
# ----------------------------
print("\n2. Final Dataset Dimensions:")
print("-" * 70)
print(f"X shape: {X_features.shape}")
print(f"y shape: {y_target.shape}")

print("\nClass distribution:")
print(y_target.value_counts(normalize=True))

print("\n✓ Feature engineering complete")
print("=" * 70)
