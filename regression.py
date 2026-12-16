
# ==================================================
# Elevate Labs - AI & ML Internship
# Task 3: Linear Regression
# Author: Nivedith S
# Project: House Price Prediction
# ==================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")

RANDOM_STATE = 42

# ==================================================
# 2. LOAD AND EXPLORE DATASET
# ==================================================

df = pd.read_csv(DATA_DIR / "housing.csv")

print("=" * 65)
print("HOUSE PRICE PREDICTION - LINEAR REGRESSION")
print("=" * 65)

print("\nOriginal dataset shape:", df.shape)

print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nDescriptive statistics:")
print(df.describe().round(2))

df.describe().to_csv(
    OUTPUT_DIR / "descriptive_statistics.csv"
)

# ==================================================
# 3. DATA PREPROCESSING
# ==================================================

df = df.drop_duplicates().copy()

numerical_features = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking"
]

categorical_features = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
    "furnishingstatus"
]

features = numerical_features + categorical_features

assert df[features + ["price"]].isnull().sum().sum() == 0

print("\nCleaned dataset shape:", df.shape)
print("Numerical features:", numerical_features)
print("Categorical features:", categorical_features)

# ==================================================
# 4. TRAIN-TEST SPLIT
# ==================================================

X = df[features]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("\n--- Train-Test Split ---")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==================================================
# 5. BASELINE MODEL
# ==================================================

baseline_model = DummyRegressor(strategy="mean")

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)

# ==================================================
# 6. SIMPLE LINEAR REGRESSION
# ==================================================

simple_model = LinearRegression()

simple_model.fit(
    X_train[["area"]],
    y_train
)

simple_predictions = simple_model.predict(
    X_test[["area"]]
)

simple_train_predictions = simple_model.predict(
    X_train[["area"]]
)

print("\n--- Simple Linear Regression ---")
print("Intercept:", round(simple_model.intercept_, 2))
print("Area coefficient:", round(simple_model.coef_[0], 2))

print(
    "Equation: Price = "
    f"{simple_model.intercept_:.2f} + "
    f"({simple_model.coef_[0]:.2f} * Area)"
)

# ==================================================
# 7. MULTIPLE LINEAR REGRESSION
# ==================================================

# Drop one reference category per categorical feature
# to avoid perfect multicollinearity from dummy variables.

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            "passthrough",
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        )
    ]
)

multiple_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# Preprocessing is fitted only on training data.
multiple_model.fit(X_train, y_train)

multiple_predictions = multiple_model.predict(X_test)

multiple_train_predictions = multiple_model.predict(
    X_train
)

print("\nMultiple linear regression trained successfully.")

# ==================================================
# 8. MODEL EVALUATION
# ==================================================

def evaluate_model(name, actual, predicted):
    mse = mean_squared_error(actual, predicted)

    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(actual, predicted)
    }


results = pd.DataFrame([
    evaluate_model(
        "Baseline",
        y_test,
        baseline_predictions
    ),
    evaluate_model(
        "Simple Linear Regression",
        y_test,
        simple_predictions
    ),
    evaluate_model(
        "Multiple Linear Regression",
        y_test,
        multiple_predictions
    )
])

print("\n--- Test Set Model Evaluation ---")
print(results.round(4).to_string(index=False))

results.to_csv(
    OUTPUT_DIR / "model_evaluation.csv",
    index=False
)

training_results = pd.DataFrame([
    evaluate_model(
        "Simple Linear Regression",
        y_train,
        simple_train_predictions
    ),
    evaluate_model(
        "Multiple Linear Regression",
        y_train,
        multiple_train_predictions
    )
])

print("\n--- Training Set Evaluation ---")
print(training_results.round(4).to_string(index=False))

training_results.to_csv(
    OUTPUT_DIR / "training_evaluation.csv",
    index=False
)

# ==================================================
# 9. COEFFICIENT INTERPRETATION
# ==================================================

feature_names = (
    multiple_model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

regressor = multiple_model.named_steps["regressor"]

coefficients = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": regressor.coef_
})

coefficients["Feature"] = (
    coefficients["Feature"]
    .str.replace("numerical__", "", regex=False)
    .str.replace("categorical__", "", regex=False)
)

coefficients["AbsoluteCoefficient"] = (
    coefficients["Coefficient"].abs()
)

coefficients = coefficients.sort_values(
    "AbsoluteCoefficient",
    ascending=False
)

print("\n--- Multiple Regression Coefficients ---")
print(coefficients.round(2).to_string(index=False))

print("\nIntercept:", round(regressor.intercept_, 2))

coefficients.to_csv(
    OUTPUT_DIR / "model_coefficients.csv",
    index=False
)

# Export reference categories for interpretation.

encoder = (
    multiple_model
    .named_steps["preprocessor"]
    .named_transformers_["categorical"]
)

reference_categories = pd.DataFrame({
    "Feature": categorical_features,
    "ReferenceCategory": [
        categories[index]
        for categories, index in zip(
            encoder.categories_,
            encoder.drop_idx_
        )
    ]
})

print("\n--- Reference Categories ---")
print(reference_categories.to_string(index=False))

reference_categories.to_csv(
    OUTPUT_DIR / "reference_categories.csv",
    index=False
)

# ==================================================
# 10. SAVE TEST PREDICTIONS
# ==================================================

predictions = pd.DataFrame({
    "ActualPrice": y_test.to_numpy(),
    "BaselinePrediction": baseline_predictions,
    "SimplePrediction": simple_predictions,
    "MultiplePrediction": multiple_predictions
}, index=y_test.index)

predictions["SimpleResidual"] = (
    predictions["ActualPrice"]
    - predictions["SimplePrediction"]
)

predictions["MultipleResidual"] = (
    predictions["ActualPrice"]
    - predictions["MultiplePrediction"]
)

predictions.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index_label="OriginalRowIndex"
)

# ==================================================
# 11. HOUSE PRICE DISTRIBUTION
# ==================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="price",
    bins=30,
    kde=True
)

plt.title("House Price Distribution")
plt.xlabel("House Price")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_price_distribution.png",
    dpi=300
)

plt.close()

# ==================================================
# 12. NUMERICAL CORRELATION MATRIX
# ==================================================

correlation = df[
    numerical_features + ["price"]
].corr()

correlation.to_csv(
    OUTPUT_DIR / "correlation_matrix.csv"
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Numerical Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_correlation_matrix.png",
    dpi=300
)

plt.close()

# ==================================================
# 13. SIMPLE LINEAR REGRESSION LINE
# ==================================================

area_range = pd.DataFrame({
    "area": np.linspace(
        df["area"].min(),
        df["area"].max(),
        200
    )
})

line_predictions = simple_model.predict(area_range)

plt.figure(figsize=(10, 6))

plt.scatter(
    X_train["area"],
    y_train,
    alpha=0.35,
    label="Training data"
)

plt.scatter(
    X_test["area"],
    y_test,
    alpha=0.65,
    label="Testing data"
)

plt.plot(
    area_range["area"],
    line_predictions,
    color="red",
    linewidth=2,
    label="Fitted regression line"
)

plt.title("Simple Linear Regression: Area vs Price")
plt.xlabel("House Area")
plt.ylabel("House Price")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_simple_regression_line.png",
    dpi=300
)

plt.close()

# ==================================================
# 14. ACTUAL VS PREDICTED PRICES
# ==================================================

for filename, title, predicted in [
    (
        "04_simple_actual_vs_predicted.png",
        "Simple Linear Regression",
        simple_predictions
    ),
    (
        "05_multiple_actual_vs_predicted.png",
        "Multiple Linear Regression",
        multiple_predictions
    )
]:

    plt.figure(figsize=(8, 7))

    plt.scatter(
        y_test,
        predicted,
        alpha=0.65
    )

    lower = min(y_test.min(), predicted.min())
    upper = max(y_test.max(), predicted.max())

    plt.plot(
        [lower, upper],
        [lower, upper],
        "r--",
        label="Perfect prediction"
    )

    plt.title(f"{title}: Actual vs Predicted")
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

    plt.close()

# ==================================================
# 15. RESIDUAL ANALYSIS
# ==================================================

residuals = y_test.to_numpy() - multiple_predictions

plt.figure(figsize=(10, 6))

plt.scatter(
    multiple_predictions,
    residuals,
    alpha=0.65
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.title("Multiple Regression Residual Plot")
plt.xlabel("Predicted Price")
plt.ylabel("Residual: Actual - Predicted")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "06_residual_plot.png",
    dpi=300
)

plt.close()

plt.figure(figsize=(10, 6))

sns.histplot(
    residuals,
    bins=25,
    kde=True
)

plt.axvline(
    x=0,
    color="red",
    linestyle="--"
)

plt.title("Residual Distribution")
plt.xlabel("Residual")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "07_residual_distribution.png",
    dpi=300
)

plt.close()

# ==================================================
# 16. MODEL PERFORMANCE COMPARISON
# ==================================================

plt.figure(figsize=(10, 6))

ax = sns.barplot(
    data=results,
    x="Model",
    y="R2"
)

ax.bar_label(
    ax.containers[0],
    fmt="%.3f"
)

plt.axhline(0, color="black", linewidth=0.8)
plt.title("Model Performance Comparison - R2")
plt.xlabel("")
plt.ylabel("Test R2 Score")
plt.xticks(rotation=10)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "08_r2_comparison.png",
    dpi=300
)

plt.close()

plt.figure(figsize=(10, 6))

ax = sns.barplot(
    data=results,
    x="Model",
    y="MAE"
)

ax.bar_label(
    ax.containers[0],
    fmt="%.0f"
)

plt.title("Model Performance Comparison - MAE")
plt.xlabel("")
plt.ylabel("Mean Absolute Error")
plt.xticks(rotation=10)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "09_mae_comparison.png",
    dpi=300
)

plt.close()

# ==================================================
# 17. COEFFICIENT VISUALIZATION
# ==================================================

plot_coefficients = coefficients.sort_values(
    "Coefficient"
)

plt.figure(figsize=(11, 8))

plt.barh(
    plot_coefficients["Feature"],
    plot_coefficients["Coefficient"]
)

plt.axvline(0, color="black", linewidth=0.8)

plt.title("Multiple Linear Regression Coefficients")
plt.xlabel("Estimated Price Change per Feature Unit")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "10_model_coefficients.png",
    dpi=300
)

plt.close()

# ==================================================
# 18. GENERATE FINDINGS REPORT
# ==================================================

best_model = results.loc[
    results["R2"].idxmax(),
    "Model"
]

simple_r2 = r2_score(
    y_test,
    simple_predictions
)

multiple_r2 = r2_score(
    y_test,
    multiple_predictions
)

area_coefficient = coefficients.loc[
    coefficients["Feature"] == "area",
    "Coefficient"
].iloc[0]

findings = f"""
HOUSE PRICE PREDICTION - FINDINGS
=================================

Dataset
-------
Total records: {len(df)}
Input features: {len(features)}
Training records: {len(X_train)}
Testing records: {len(X_test)}

Model Evaluation
----------------
{results.round(4).to_string(index=False)}

Best model by test R2: {best_model}

Simple Regression
-----------------
Intercept: {simple_model.intercept_:.2f}
Area coefficient: {simple_model.coef_[0]:.2f}
Test R2: {simple_r2:.4f}

Interpretation:
An increase of one area unit is associated with
an estimated price change of
{simple_model.coef_[0]:.2f} price units.

Multiple Regression
-------------------
Intercept: {regressor.intercept_:.2f}
Test R2: {multiple_r2:.4f}
Area coefficient: {area_coefficient:.2f}

Interpretation:
Holding other included features constant,
one additional area unit is associated with
an estimated price change of
{area_coefficient:.2f} price units.

Categorical coefficients represent estimated
differences relative to their reference categories.

Reference Categories
--------------------
{reference_categories.to_string(index=False)}

Regression Coefficients
-----------------------
{coefficients.round(2).to_string(index=False)}

Residual Analysis
-----------------
Mean test residual: {residuals.mean():.2f}
Residual standard deviation: {residuals.std():.2f}

Evaluation Metrics
------------------
MAE: Average absolute prediction error.
MSE: Average squared prediction error.
RMSE: Square root of mean squared error.
R2: Performance relative to predicting the
mean of the observed target values.

Limitations
-----------
1. Linear regression assumes an approximately
   linear conditional relationship.
2. Outliers may influence model coefficients.
3. Correlated features can affect coefficient
   stability and interpretation.
4. Coefficients represent associations,
   not necessarily causal effects.
5. Raw coefficient magnitudes are not directly
   comparable across different feature units.
6. Results are based on one train-test split.
7. Predictions outside the observed feature
   ranges may be unreliable.
8. Currency and area units are not independently
   verified from the CSV file.
"""

print(findings)

(OUTPUT_DIR / "key_findings.txt").write_text(
    findings,
    encoding="utf-8"
)

# ==================================================
# 19. FINAL VALIDATION
# ==================================================

assert len(X_train) + len(X_test) == len(df)

assert set(X_train.index).isdisjoint(X_test.index)

assert len(simple_predictions) == len(y_test)

assert len(multiple_predictions) == len(y_test)

assert np.isfinite(simple_predictions).all()

assert np.isfinite(multiple_predictions).all()

assert np.isfinite(
    results[["MAE", "MSE", "RMSE", "R2"]]
    .to_numpy()
).all()

assert len(list(OUTPUT_DIR.glob("*.png"))) >= 10

print("\n" + "=" * 65)
print("SUCCESS: All regression operations completed.")
print("Visualizations generated:",
      len(list(OUTPUT_DIR.glob("*.png"))))
print("TASK 3 COMPLETED SUCCESSFULLY.")
print("=" * 65)
