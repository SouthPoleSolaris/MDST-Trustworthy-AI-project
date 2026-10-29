import truststore
truststore.inject_into_ssl()

from ucimlrepo import fetch_ucirepo
from pathlib import Path
import pandas as pd

# Fetch Heart Disease dataset
heart_disease = fetch_ucirepo(id=45)

# Extract features and targets
X = heart_disease.data.features
y = heart_disease.data.targets

# Combine into one DataFrame
df = pd.concat([X, y], axis=1)

# Find project root and data folder
project_root = Path(__file__).resolve().parent
data_folder = project_root / "data"
data_folder.mkdir(exist_ok=True)

# Save dataset
df.to_csv(data_folder / "heart_disease.csv", index=False)

print("Dataset saved successfully!")
print(df.head())
print("Dataset shape:", df.shape)
