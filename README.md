# Heart Disease Prediction

A beginner-friendly machine learning project that predicts whether a patient has heart disease from 13 clinical measurements, using logistic regression and a scikit-learn preprocessing pipeline.

> **Disclaimer:** This is an educational project. It is not a medical tool and must not be used for diagnosis.

## Overview

- **Task:** binary classification on the `target` column (documented as 1 = heart disease, 0 = no heart disease)
- **Model:** Logistic Regression
- **Preprocessing:** `StandardScaler` for numeric features and `OneHotEncoder` for categorical features, combined in a single `ColumnTransformer` inside a `Pipeline`
- **Validation:** 5-fold cross-validation on the training set, then a final check on a held-out test set

## Dataset

The [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Cleveland subset): 303 patients, 13 features and 1 target. The classes are roughly balanced (165 vs 138).

| Feature | Description | Type |
|---|---|---|
| `age` | Age in years | Numeric |
| `sex` | 1 = male, 0 = female | Categorical |
| `cp` | Chest pain type | Categorical |
| `trestbps` | Resting blood pressure | Numeric |
| `chol` | Serum cholesterol (mg/dl) | Numeric |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true) | Categorical |
| `restecg` | Resting ECG result | Categorical |
| `thalach` | Maximum heart rate achieved | Numeric |
| `exang` | Exercise-induced angina (1 = yes) | Categorical |
| `oldpeak` | ST depression induced by exercise | Numeric |
| `slope` | Slope of the peak exercise ST segment | Categorical |
| `ca` | Number of major vessels (fluoroscopy) | Categorical |
| `thal` | Thallium stress test result | Categorical |

## Approach

1. **Exploratory analysis:** checked missing values, plotted distributions (age, resting blood pressure, cholesterol, max heart rate) and looked for outliers using the 3-standard-deviation rule.
2. **Outliers:** a few values were flagged (2 in `trestbps`, 4 in `chol`, 1 in `thalach`) but kept, since extreme values are plausible in medical data.
3. **Split:** 80/20 train-test split (`random_state=42`).
4. **Pipeline:** numeric columns are standardized and categorical columns are one-hot encoded in one `ColumnTransformer`, followed by `LogisticRegression`. The category codes in this dataset are labels rather than quantities (for example `thal` = 1, 2, 3 are different test results), so one-hot encoding avoids the model treating them as ordered numbers.
5. **Evaluation:** 5-fold cross-validation on the training data, then a single score on the test set.

## Results

| Evaluation | Accuracy |
|---|---|
| 5-fold cross-validation (training set), mean ± std | **83.4% ± 6.4%** |
| Held-out test set (61 patients) | 88.5% |

Individual cross-validation folds ranged from 75.0% to 91.7%. With only 303 rows, results move a lot between splits, so the cross-validated average is the more reliable number. The test set is small (one prediction is worth about 1.6%), so treat the test score as a rough check only.

## Known limitations and next steps

- **Small, single-source data:** 303 patients from one hospital, so the model may not generalize to other populations.
- **Data quality:** a few rows use category codes outside the documented range (`thal = 0`, `ca = 4`) and there is one duplicate row. These have not been removed yet.
- **Label check:** some correlations in this copy of the dataset point the opposite way to medical expectations, so the direction of `target` should be verified against the source documentation.
- **Metrics:** only accuracy is reported so far. Recall and ROC-AUC matter more for a medical problem and are the natural next addition.
- **Possible extensions:** stratified splitting, comparing other models, interpreting the model coefficients, and wrapping the pipeline in a small Streamlit app.

## How to run

```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook heart_disease.ipynb
```

Keep `heart-disease.csv` in the same folder as the notebook.

## Project structure

```
.
├── heart_disease.ipynb   # EDA, pipeline, evaluation
├── heart-disease.csv     # dataset
└── README.md
```

## Tech stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## What I learned

- Why data should be split before fitting a scaler or encoder, and how a `Pipeline` keeps that clean.
- Why categorical codes need one-hot encoding with logistic regression.
- Why a cross-validation result should be reported as a mean with its spread, not as the best fold.

## Author

Ayush
