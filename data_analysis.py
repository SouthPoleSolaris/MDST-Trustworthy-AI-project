
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD DATA
# ==========================================

# Replace this with the path to your downloaded dataset.
# For example: "data/processed.cleveland.data"
DATA_PATH = Path("../data/heart_disease_cleveland.csv")

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {DATA_PATH}. Update DATA_PATH "
        "to the location of your dataset."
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
output = Path("eda_results")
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

print("\nColumn data types:")
print(df.dtypes)

print("\nDuplicate rows:")
print(df.duplicated().sum())


# ==========================================
# 3. MISSING VALUE ANALYSIS
# ==========================================

print("\n===== MISSING VALUES =====")

missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": df.isna().mean() * 100
})

print(missing)

missing.to_csv(output / "missing_values.csv")

plt.figure(figsize=(10, 5))
missing["missing_count"].plot(kind="bar")

plt.title("Missing Values by Feature")
plt.ylabel("Number of Missing Values")
plt.xlabel("Feature")
plt.tight_layout()

plt.savefig(output / "missing_values.png")
plt.close()


# ==========================================
# 4. DESCRIPTIVE STATISTICS
# ==========================================

print("\n===== DESCRIPTIVE STATISTICS =====")

continuous = [
    col for col in
    ["age", "trestbps", "chol", "thalach", "oldpeak"]
    if col in df.columns
]

stats = df[continuous].agg(
    ["count", "mean", "median", "std", "min", "max"]
).T

stats["variance"] = df[continuous].var()
stats["skewness"] = df[continuous].skew()

print(stats.round(2))

stats.to_csv(output / "descriptive_statistics.csv")


# ==========================================
# 5. TARGET DISTRIBUTION
# ==========================================

print("\n===== HEART DISEASE DISTRIBUTION =====")

counts = df["heart_disease"].value_counts(
    dropna=False
).sort_index()

print(counts)

print("\nPercentages:")
print(
    (df["heart_disease"].value_counts(
        normalize=True
    ) * 100).round(2)
)

plt.figure(figsize=(6, 4))
sns.countplot(
    data=df,
    x="heart_disease",
    order=[0, 1]
)

plt.title("Heart Disease Distribution")
plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
plt.ylabel("Number of Patients")
plt.tight_layout()

plt.savefig(output / "target_distribution.png")
plt.close()


# ==========================================
# 6. STATISTICS BY DISEASE STATUS
# ==========================================

print("\n===== GROUP COMPARISON =====")

group_stats = df.groupby(
    "heart_disease"
)[continuous].agg(["mean", "median", "std"])

print(group_stats.round(2))

group_stats.to_csv(output / "group_statistics.csv")

# Compare continuous measurements
for col in continuous:
    plt.figure(figsize=(6, 4))

    plt.figure(figsize=(6, 4))

sns.boxplot(
    data=df,
    x=df["heart_disease"].astype("category"),
    y=df[col]
)

plt.title(f"{col} by Heart Disease Status")
plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
plt.tight_layout()

plt.savefig(output / f"{col}_boxplot.png")
plt.close()

plt.title(f"{col} by Heart Disease Status")
plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
plt.tight_layout()

plt.savefig(output / f"{col}_boxplot.png")
plt.close()


# ==========================================
# 7. CATEGORICAL VARIABLES
# ==========================================

print("\n===== CATEGORICAL ANALYSIS =====")

categorical = [
    col for col in [
        "sex", "cp", "fbs", "restecg",
        "exang", "slope", "ca", "thal"
    ]
    if col in df.columns
]

for col in categorical:
    print(f"\nFeature: {col}")

    # Proportion with heart disease per category
    summary = df.groupby(
        col, dropna=False
    )["heart_disease"].agg(
        ["count", "sum", "mean"]
    )

    summary["prevalence_percent"] = (
        summary["mean"] * 100
    )

    print(summary.round(2))

    summary.to_csv(
        output / f"{col}_prevalence.csv"
    )

    plt.figure(figsize=(7, 4))

    sns.barplot(
        data=df,
        x=col,
        y="heart_disease",
        errorbar=None
    )

    plt.title(f"Disease Prevalence by {col}")
    plt.ylabel("Proportion with Heart Disease")
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(
        output / f"{col}_prevalence.png"
    )
    plt.close()


# ==========================================
# 8. AGE GROUP ANALYSIS
# ==========================================

if "age" in df.columns:
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 40, 50, 60, 70, np.inf],
        labels=[
            "Under 40", "40-49", "50-59",
            "60-69", "70+"
        ],
        right=False
    )

    age_stats = df.groupby(
        "age_group", observed=True
    )["heart_disease"].agg(
        ["count", "mean"]
    )

    age_stats["prevalence_percent"] = (
        age_stats["mean"] * 100
    )

    print("\n===== AGE GROUP ANALYSIS =====")
    print(age_stats.round(2))

    age_stats.to_csv(
        output / "age_group_statistics.csv"
    )


# ==========================================
# 9. CORRELATION ANALYSIS
# ==========================================

print("\n===== CORRELATIONS =====")

# Correlation on continuous measurements,
# with the binary outcome included.
corr_cols = continuous + ["heart_disease"]
corr = df[corr_cols].corr()

print(corr.round(3))

corr.to_csv(output / "correlations.csv")

plt.figure(figsize=(9, 7))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f"
)

plt.title("Continuous Feature Correlations")
plt.tight_layout()

plt.savefig(output / "correlation_heatmap.png")
plt.close()


# ==========================================
# 10. NUMERICAL DISTRIBUTIONS
# ==========================================

for col in continuous:
    plt.figure(figsize=(7, 4))

    sns.histplot(
        data=df,
        x=col,
        hue="heart_disease",
        bins=20,
        stat="density",
        common_norm=False,
        element="step"
    )

    plt.title(f"Distribution of {col}")
    plt.tight_layout()

    plt.savefig(
        output / f"{col}_distribution.png"
    )
    plt.close()


# ==========================================
# 11. CHECK FOR POSSIBLE OUTLIERS
# ==========================================

print("\n===== POTENTIAL OUTLIERS =====")

outlier_results = []

for col in continuous:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = (
        (df[col] < lower) |
        (df[col] > upper)
    )

    outlier_results.append({
        "feature": col,
        "lower_bound": lower,
        "upper_bound": upper,
        "potential_outliers": outliers.sum()
    })

outliers_df = pd.DataFrame(outlier_results)

print(outliers_df)

outliers_df.to_csv(
    output / "potential_outliers.csv",
    index=False
)


print("\nAnalysis complete!")
print(f"Results saved in: {output.resolve()}")


# ==========================================
# ADDITIONAL EDA: CLINICAL RELATIONSHIPS
# ==========================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

output = Path("eda_results")
output.mkdir(exist_ok=True)


# ==========================================
# 1. DISEASE PREVALENCE BY CLINICAL CATEGORY
# ==========================================

features = ["cp", "exang", "ca", "thal"]

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

for ax, feature in zip(axes.flat, features):
    summary = (
        df.groupby(feature, dropna=False)["heart_disease"]
        .agg(["mean", "count"])
        .reset_index()
    )

    # Convert categories, including NaN, to strings
    labels = [
        "Missing" if pd.isna(value) else str(value)
        for value in summary[feature]
    ]

    rates = summary["mean"].to_numpy() * 100
    n = summary["count"].to_numpy()
    p = summary["mean"].to_numpy()

    # 95% Wilson confidence intervals
    z = 1.96
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(
        p * (1 - p) / n + z**2 / (4 * n**2)
    ) / denom

    yerr = np.array([
        (p - (center - half)) * 100,
        ((center + half) - p) * 100
    ])

    # Numeric positions prevent Matplotlib category errors
    positions = np.arange(len(labels))

    ax.bar(
        positions,
        rates,
        color="steelblue"
    )

    ax.errorbar(
        positions,
        rates,
        yerr=yerr,
        fmt="none",
        color="black",
        capsize=4
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)

    for i, (rate, count) in enumerate(zip(rates, n)):
        ax.text(
            i,
            min(105, rate + 5),
            f"n={count}",
            ha="center",
            fontsize=9
        )

    ax.set_title(f"Disease Prevalence by {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Prevalence (%)")
    ax.set_ylim(0, 115)

plt.tight_layout()
plt.savefig(output / "clinical_prevalence.png", dpi=200)
plt.close()


# ==========================================
# 2. DISEASE PREVALENCE BY NUMERICAL RANGES
# ==========================================

continuous = ["age", "chol", "thalach", "oldpeak"]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for ax, feature in zip(axes.flat, continuous):
    temp = df[[feature, "heart_disease"]].dropna().copy()

    # Approximately equally populated groups
    temp["range"] = pd.qcut(
        temp[feature],
        q=4,
        duplicates="drop"
    )

    summary = temp.groupby(
        "range", observed=True
    )["heart_disease"].agg(["mean", "count"])

    labels = [
        f"{str(index)}\nn={int(row['count'])}"
        for index, row in summary.iterrows()
    ]

    positions = np.arange(len(summary))

    ax.bar(
        positions,
        summary["mean"].to_numpy() * 100,
        color="teal"
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(f"Disease Prevalence by {feature}")
    ax.set_ylabel("Prevalence (%)")
    ax.set_ylim(0, 100)

plt.tight_layout()
plt.savefig(output / "continuous_prevalence.png", dpi=200)
plt.close()


# ==========================================
# 3. AGE AND SEX SUBGROUP PREVALENCE
# ==========================================

temp = df.copy()

temp["age_group"] = pd.cut(
    temp["age"],
    bins=[0, 40, 50, 60, 70, np.inf],
    labels=["<40", "40-49", "50-59", "60-69", "70+"],
    right=False
)

grouped = temp.groupby(
    ["age_group", "sex"],
    observed=True
)["heart_disease"].agg(["mean", "count"])

rates = (grouped["mean"] * 100).unstack()
counts = grouped["count"].unstack()

annotations = rates.copy().astype(object)

for i in rates.index:
    for j in rates.columns:
        if pd.notna(rates.loc[i, j]):
            annotations.loc[i, j] = (
                f"{rates.loc[i, j]:.1f}%\n"
                f"n={int(counts.loc[i, j])}"
            )
        else:
            annotations.loc[i, j] = ""

plt.figure(figsize=(8, 6))

sns.heatmap(
    rates,
    annot=annotations,
    fmt="",
    cmap="YlOrRd",
    vmin=0,
    vmax=100,
    linewidths=0.5
)

plt.title("Heart Disease Prevalence by Age and Sex")
plt.xlabel("Recorded Sex (0 = Female, 1 = Male)")
plt.ylabel("Age Group")
plt.tight_layout()

plt.savefig(
    output / "age_sex_heatmap.png",
    dpi=200
)
plt.close()


# ==========================================
# 4. RELATIONSHIP BETWEEN EXERCISE VARIABLES
# ==========================================

plt.figure(figsize=(9, 6))

# Use strings for categorical hue labels
exercise_df = df[
    ["thalach", "oldpeak", "heart_disease"]
].dropna().copy()

exercise_df["disease_label"] = exercise_df[
    "heart_disease"
].map({
    0: "No Heart Disease",
    1: "Heart Disease"
})

sns.scatterplot(
    data=exercise_df,
    x="thalach",
    y="oldpeak",
    hue="disease_label",
    hue_order=["No Heart Disease", "Heart Disease"],
    palette={
        "No Heart Disease": "steelblue",
        "Heart Disease": "darkorange"
    },
    alpha=0.7
)

plt.title("Maximum Heart Rate vs ST Depression")
plt.xlabel("Maximum Heart Rate (bpm)")
plt.ylabel("ST Depression (oldpeak)")
plt.legend(title="Diagnosis")
plt.tight_layout()

plt.savefig(
    output / "exercise_relationship.png",
    dpi=200
)
plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="age", y="thalach", hue="heart_disease", alpha=0.7)
plt.title("Max Heart Rate vs Age")
plt.xlabel("Age (years)")
plt.ylabel("Max heart rate (thalach)")
plt.show()

print("\nAdditional EDA complete!")
print(f"Graphs saved in: {output.resolve()}")

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Target and features
y = (df["num"] > 0).astype(int)
df["cp_asymptomatic"] = (df["cp"] == 4).astype(int)

cont = ["thalach", "oldpeak"]
binary = ["exang", "cp_asymptomatic", "sex"]
X = df[cont + binary]

# Model: scale the continuous columns, leave the 0/1 columns as they are
pre = ColumnTransformer([("num", StandardScaler(), cont)], remainder="passthrough")
model = make_pipeline(pre, LogisticRegression(max_iter=1000))

# Cross-validated performance
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
print(f"CV AUC: {auc.mean():.3f} +/- {auc.std():.3f}")

# Fit on all data and show odds ratios
model.fit(X, y)
odds = np.exp(model[-1].coef_[0])
print(pd.Series(odds, index=cont + binary).round(2).sort_values(ascending=False))
import joblib
m = joblib.load("logit_model.joblib")
m.predict_proba(new_X)[:, 1]