
import pandas as pd
from pathlib import Path
import truststore

# Use Windows trusted SSL certificates
truststore.inject_into_ssl()

# Direct URL for ONLY the processed Cleveland database
url = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

# Column names from UCI documentation
columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

# Download Cleveland dataset
df = pd.read_csv(
    url,
    header=None,
    names=columns,
    na_values="?"
)

# Verify expected Cleveland dataset dimensions
assert df.shape == (303, 14), "Unexpected dataset dimensions"

# Save to project data folder
project_root = Path(__file__).resolve().parent
data_folder = project_root / "data"
data_folder.mkdir(parents=True, exist_ok=True)

output_path = data_folder / "heart_disease_cleveland.csv"
df.to_csv(output_path, index=False)

print("Cleveland dataset downloaded successfully!")
print("Saved to:", output_path)
print("Dataset shape:", df.shape)
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())
