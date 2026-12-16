# House Price Prediction Using Linear Regression

**Elevate Labs — AI & ML Internship | Task 3**

## Objective

Implement simple and multiple linear regression models to predict house prices, evaluate their performance and interpret regression coefficients.

## Technologies Used

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Dataset

The housing dataset contains 545 records and 13 columns, including 12 input features and one target variable.

Dataset source: [Housing Price Prediction](https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction)

### Numerical Features

- Area
- Bedrooms
- Bathrooms
- Stories
- Parking

### Categorical Features

- Main road access
- Guest room
- Basement
- Hot water heating
- Air conditioning
- Preferred area
- Furnishing status

Target variable: `price`

## Methodology

1. Imported and explored the housing dataset.
2. Checked for missing values and duplicate records.
3. Split the dataset into 80% training and 20% testing data using a fixed random seed of 42.
4. Implemented a mean-prediction baseline model.
5. Trained a simple linear regression model using area.
6. Applied one-hot encoding to categorical features.
7. Trained a multiple linear regression model using all 12 input features.
8. Evaluated models using MAE, MSE, RMSE and R².
9. Analyzed regression coefficients and residuals.
10. Generated visualizations and analytical reports.

Preprocessing was fitted exclusively on training data to prevent data leakage.

## Model Performance

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Baseline | 1,748,624.61 | 5.145177e+12 | 2,268,298.23 | -0.0179 |
| Simple Linear Regression | 1,474,748.13 | 3.675287e+12 | 1,917,103.70 | 0.2729 |
| Multiple Linear Regression | 970,043.40 | 1.754319e+12 | 1,324,506.96 | 0.6529 |

Multiple linear regression achieved the best performance, reducing mean absolute error by approximately 34.22% compared with simple linear regression.

## Simple Linear Regression Equation

```text
Predicted Price = 2512254.26 + (425.73 × Area)
```

An additional unit of area is associated with an estimated increase of 425.73 price units in the simple regression model.

## Multiple Regression Coefficient Interpretation

| Feature | Coefficient |
|---|---:|
| Bathrooms | 1,094,444.79 |
| Air conditioning | 791,426.74 |
| Hot water heating | 684,649.89 |
| Preferred area | 629,890.57 |
| Stories | 407,476.59 |
| Bedrooms | 76,778.70 |
| Area | 235.97 |
| Unfurnished | -413,645.06 |

Each coefficient represents an estimated change in price while holding the other included features constant. Categorical coefficients are interpreted relative to their reference categories.

## Visualizations

### House Price Distribution

![Price Distribution](outputs/01_price_distribution.png)

### Correlation Matrix

![Correlation Matrix](outputs/02_correlation_matrix.png)

### Simple Linear Regression

![Regression Line](outputs/03_simple_regression_line.png)

### Simple Regression Predictions

![Simple Predictions](outputs/04_simple_actual_vs_predicted.png)

### Multiple Regression Predictions

![Multiple Predictions](outputs/05_multiple_actual_vs_predicted.png)

### Residual Analysis

![Residual Plot](outputs/06_residual_plot.png)

![Residual Distribution](outputs/07_residual_distribution.png)

### Model Comparison

![R2 Comparison](outputs/08_r2_comparison.png)

![MAE Comparison](outputs/09_mae_comparison.png)

### Regression Coefficients

![Coefficients](outputs/10_model_coefficients.png)

## Project Structure

```text
House-Price-Prediction-Linear-Regression/
├── data/
│   └── housing.csv
├── outputs/
│   ├── 10 visualization files
│   ├── correlation_matrix.csv
│   ├── descriptive_statistics.csv
│   ├── model_coefficients.csv
│   ├── model_evaluation.csv
│   ├── reference_categories.csv
│   ├── test_predictions.csv
│   ├── training_evaluation.csv
│   └── key_findings.txt
├── regression.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

```bash
pip install -r requirements.txt
python regression.py
```

All visualizations and analytical reports are automatically generated inside the outputs directory.

## Limitations

- Linear regression assumes an approximately linear conditional relationship.
- Outliers and correlated features may affect model coefficients.
- Coefficients represent associations rather than causal relationships.
- Raw coefficient magnitudes are not directly comparable across different feature units.
- Model performance is based on a single train-test split.
- Currency and area units have not been independently verified.
- Predictions outside the observed feature ranges may be unreliable.

## Conclusion

Multiple linear regression performed substantially better than simple linear regression and the baseline model. Including structural characteristics and property amenities alongside area improved predictive performance.

The project demonstrates regression modeling, categorical feature encoding, model evaluation, residual analysis and coefficient interpretation.

## Author

Nivedith S

AI & ML Internship — Elevate Labs