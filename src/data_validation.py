import argparse
import pandas as pd
import numpy as np
import os
import sys

# ----------------------------
# Argument Parsing
# ----------------------------
parser = argparse.ArgumentParser(description="Data Validation Stage")
parser.add_argument("--input", required=True, help="Input CSV file path")
parser.add_argument("--output", required=True, help="Validated data directory")
args = parser.parse_args()

# ----------------------------
# Validate Paths
# ----------------------------
if not os.path.exists(args.input):
    raise FileNotFoundError(f"Input file not found: {args.input}")

os.makedirs(args.output, exist_ok=True)

# ----------------------------
# Load Dataset
# ----------------------------
telecom_churn_df = pd.read_csv(args.input)
df_clean = telecom_churn_df.copy()

print("=" * 70)
print("DATA QUALITY ASSESSMENT")
print("=" * 70)

# 1. Missing Values Analysis
print("\n1. Missing Values Check:")
print("-" * 70)
missing_values = df_clean.isnull().sum()
missing_pct = (missing_values / len(df_clean)) * 100
missing_df = pd.DataFrame({
    "Missing Count": missing_values,
    "Percentage": missing_pct
})
missing_df = missing_df[missing_df["Missing Count"] > 0]

if not missing_df.empty:
    print(missing_df)
else:
    print("✓ No missing values detected")

# 2. Data Types
print("\n2. Data Types:")
print("-" * 70)
print(df_clean.dtypes)

# 3. Duplicate Records
print("\n3. Duplicate Records:")
print("-" * 70)
duplicates = df_clean.duplicated().sum()
print(f"Total duplicates: {duplicates}")
if duplicates > 0:
    df_clean.drop_duplicates(inplace=True)
    print(f"✓ Removed {duplicates} duplicate records")

# 4. Categorical Feature Inspection
print("\n4. Categorical Features:")
print("-" * 70)
categorical_cols = df_clean.select_dtypes(include="object").columns
for col in categorical_cols:
    print(f"{col}: {df_clean[col].nunique()} unique values")

# 5. Numerical Feature Summary
print("\n5. Numerical Features:")
print("-" * 70)
numerical_cols = df_clean.select_dtypes(include=np.number).columns
print(df_clean[numerical_cols].describe())

# 6. Range Checks
print("\n6. Range Validation:")
print("-" * 70)
print(f"Tenure: {df_clean['tenure'].min()} → {df_clean['tenure'].max()}")
print(f"MonthlyCharges: {df_clean['MonthlyCharges'].min():.2f} → {df_clean['MonthlyCharges'].max():.2f}")
print(f"TotalCharges: {df_clean['TotalCharges'].min():.2f} → {df_clean['TotalCharges'].max():.2f}")

# 7. Target Distribution
print("\n7. Churn Distribution:")
print("-" * 70)
churn_dist = df_clean["Churn"].value_counts()
print(churn_dist)
print(churn_dist / churn_dist.sum() * 100)

# ----------------------------
# Save Validated Dataset
# ----------------------------
output_file = os.path.join(args.output, "churn_customer_validated.csv")
df_clean.to_csv(output_file, index=False)

print("\n" + "=" * 70)
print("✓ Data validation complete")
print(f"Validated data saved to: {output_file}")
print("=" * 70)
