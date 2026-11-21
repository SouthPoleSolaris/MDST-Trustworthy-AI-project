
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    RocCurveDisplay
)
from xgboost import XGBClassifier


# Load Cleveland heart disease dataset
df = pd.read_csv("data/heart_disease_cleveland.csv")

# Define target: 0 = no disease, 1 = heart disease
y = (df["num"] > 0).astype(int)

# Use only thalach and oldpeak as predictors
X = df[["thalach", "oldpeak"]].copy()

# Handle missing feature values
X = X.apply(pd.to_numeric, errors="coerce")
valid_rows = X.notna().all(axis=1) & df["num"].notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows]

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Define models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=1000)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        max_depth=4,
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42
    )
}

# Set up 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

# Train and evaluate each model
for name, model in models.items():

    print(f"\n{'=' * 50}")
    print(name)
    print("=" * 50)

    # Cross-validation on training data only
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc"
    )

    # Train model
    model.fit(X_train, y_train)

    # Generate predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nCross-validation ROC-AUC scores:")
    print(cv_scores)
    print("Mean CV ROC-AUC:", round(cv_scores.mean(), 3))

    results.append({
        "Model": name,
        "CV ROC-AUC": round(cv_scores.mean(), 3),
        "CV Std": round(cv_scores.std(), 3),
        "Test ROC-AUC": round(auc, 3),
        "Accuracy": round(accuracy, 3)
    })

# Save results
results_df = pd.DataFrame(results)
print("\nModel Comparison:")
print(results_df.to_string(index=False))

results_df.to_csv("model_results.csv", index=False)

# Plot ROC curves
fig, ax = plt.subplots()

for name, model in models.items():
    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
        name=name,
        ax=ax
    )

plt.title("ROC Curves - Cleveland Heart Disease")
plt.savefig("roc_curves.png", dpi=200, bbox_inches="tight")
plt.close()

print("\nSaved model_results.csv and roc_curves.png")
