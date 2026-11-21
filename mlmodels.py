# ML Models:
# Logistic Regression
# Random Forest
# XGBoost

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, RocCurveDisplay


# Load data
df = pd.read_csv("data/heart_disease_cleveland.csv")

# Target: 0 = no heart disease, 1 = heart disease (num 1 to 4)
y = (df["num"] > 0).astype(int)

# 7 features from main.py being used
features = ["age", "thalach", "oldpeak", "sex", "exang", "cp", "slope"]
X = df[features]

# cp and slope are category codes, not amounts,
# so give each category its own 0/1 column
X = pd.get_dummies(X, columns=["cp", "slope"], dtype=int)


# Divy up the data for 80% train and 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# Yeah these are the models
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1)),
    "Random Forest": RandomForestClassifier(n_estimators=500, max_depth=4, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
}


# Train and grade the models
# icl idk whats going on in some parts here since i just copied
# my old code from my last project, if ygs wanna use AI or something to decode it go for it
# but im way too tired rn and I gotta be up in like 5 hours
results = []

for name, model in models.items():
    cv_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc").mean()

    # train by the training data
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    chance_of_disease = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "CV ROC-AUC": round(cv_auc, 3),
        "Test ROC-AUC": round(roc_auc_score(y_test, chance_of_disease), 3),
        "Accuracy": round(accuracy_score(y_test, predictions), 3),
        "Recall": round(recall_score(y_test, predictions), 3),  # share of sick patients caught
    })


# Save and print results
results = pd.DataFrame(results)
print(results.to_string(index=False))
results.to_csv("model_results.csv", index=False)

# Curves or smth it worked before
for name, model in models.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=plt.gca())
plt.title("ROC Curves on the Test Set")
plt.savefig("roc_curves.png", dpi=200)
print("\nSaved model_results.csv and roc_curves.png")