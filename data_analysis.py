
from pathlib import Path
import pandas as pd

# Load Cleveland heart disease dataset
project_root = Path(__file__).resolve().parent
df = pd.read_csv(project_root / "data" / "heart_disease_cleveland.csv")

print("Dataset preview:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset columns:")
print(df.columns.tolist())

# Check target values before conversion
print("\nOriginal target distribution:")
print(df["num"].value_counts(dropna=False))

# Verify that target contains only valid values
assert df["num"].notna().all(), "Target contains missing values"
assert df["num"].isin([0, 1, 2, 3, 4]).all(), "Invalid target values"

# Convert num into a binary target
# 0 = No heart disease
# 1 = Heart disease present
y = (df["num"] > 0).astype(int)

print("\nBinary target distribution:")
print(y.value_counts())

print("\nTarget proportions:")
print(y.value_counts(normalize=True))

# Select the two predictor variables
X = df[["thalach", "oldpeak"]].copy()

print("\nSelected predictors:")
print(X.head())

print("\nMissing predictor values:")
print(X.isnull().sum())

print("\nFeature statistics:")
print(X.describe())

# Final verification
print("\nNumber of observations:", len(X))
print("Predictors:", X.columns.tolist())
print("Target: num (binary)")
print("Target values:", sorted(y.unique()))
print("Missing target values:", df["num"].isnull().sum())
