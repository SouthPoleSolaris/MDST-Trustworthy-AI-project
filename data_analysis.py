
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD DATA
# ==========================================

# Resolve paths relative to this script, not the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "heart_disease_cleveland.csv"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

if not DATA_PATH.exists():
    fallback_path = PROJECT_ROOT / "data" / "heart_disease.csv"
    if fallback_path.exists():
        DATA_PATH = fallback_path

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find the Cleveland dataset at {DATA_PATH}. "
        "Run download_data.py or update DATA_PATH."
    )

# Standard raw Cleveland file has no headers.
if DATA_PATH.suffix.lower() == ".csv":
    df = pd.read_csv(DATA_PATH, na_values=["?"])
else:
    df = pd.read_csv(
        DATA_PATH, header=None,
        names=COLUMNS, na_values=["?"]
    )

df.columns = df.columns.str.strip().str.lower()

# Convert expected numeric variables.
for col in COLUMNS:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

target = "num" if "num" in df.columns else "target"

if target not in df.columns:
    raise ValueError("No 'num' or 'target' column found.")

# Create a binary diagnosis indicator.
# 0 = no heart disease, 1 = disease present
df["heart_disease"] = np.where(
    df[target].notna(),
    (df[target] > 0).astype(int),
    np.nan
)

# Folder for output files
output = PROJECT_ROOT / "eda_results"
output.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# 2. DATASET OVERVIEW
# ==========================================

print("\n===== DATASET OVERVIEW =====")

print("Number of patients:", len(df))
print("Number of columns:", len(df.columns))
print("\nFirst 5 rows:")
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
