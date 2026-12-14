# Texas State Employee Salary Prediction (`PRCP-1024`)

End-to-end Exploratory Data Analysis, compensation disparity analysis, and leak-free Regression modeling on **149,481** payroll records across **113 Texas state government agencies**.

---

## Problem Statement
1. **EDA & Data Quality:** Inspect payroll structure, missing values, date parsing anomalies, and right-skewed salary distributions.
2. **Predictive Modeling (Regression):** Predict employee **`ANNUAL`** salary without target leakage (`MONTHLY`, `HRLY RATE`) or demographic bias (`ETHNICITY`, `GENDER`).
3. **Analytical Insights (Task 3):** Identify salary outliers, measure agency-level manager vs. employee wage disparities, and evaluate salary/headcount trends across hire cohorts.

---

## Key Engineering Decisions
- **Leakage & Fairness Control:** Dropped `MONTHLY` (`ANNUAL / 12`), `HRLY RATE`, 5 >99.9% empty admin flag columns, personal IDs, and excluded `ETHNICITY`/`GENDER` from `X`.
- **Date Repair & Feature Engineering:** Caught a 2-digit year parsing bug in `EMPLOY DATE` (1960s hires parsed as `2068`), corrected with `pd.DateOffset(years=100)`, and engineered `TENURE_YEARS` from the dataset snapshot date.
- **Grouped Validation (`GroupShuffleSplit` & `GroupKFold`):** Grouped splits on `STATE NUMBER` so employees holding two part-time state jobs never leaked across train/test/CV folds.
- **High-Cardinality Encoding Breakthrough:** Replacing alphabetical `OrdinalEncoder` (`R² = 0.7931`) with cross-fitted `TargetEncoder` inside a `Pipeline` solved the 255-bin bottleneck across **1,422 `CLASS TITLE`s**, boosting `HistGradientBoostingRegressor` to **`R² = 0.9416`**.

---

## Model Comparison (Held-Out 20% Grouped Test Set)

| Model | Preprocessing | MAE (USD) | RMSE (USD) | R² |
|---|---|---|---|---|
| Dummy Baseline (mean) | None | $17,058 | $25,277 | 0.0000 |
| HistGradientBoosting (Untuned) | Passthrough + `OrdinalEncoder` | $5,945 | $11,497 | 0.7931 |
| Ridge Regression (`alpha=1.0`) | `StandardScaler` + `OneHotEncoder` | $3,396 | $6,316 | 0.9376 |
| HistGradientBoosting (Untuned) | Passthrough + `TargetEncoder` | $3,300 | $6,167 | 0.9405 |
| **HistGradientBoosting (Tuned, `GridSearchCV`)** | **Passthrough + `TargetEncoder` (`GroupKFold`, k=3)** | **$3,264** | **$6,106** | **0.9416** |

---

## Key Findings
- **Top Salary Driver (Permutation Importance):** `CLASS TITLE` (`1.653` R² drop) overwhelmingly drives Texas state pay, followed by `STATUS`, `AGENCY NAME`, `HRS PER WK`, and `TENURE_YEARS`.
- **Outliers (Tukey IQR):** 9,018 high outliers (`> $91,617`) are valid senior executives (up to **$553,500** for Chief Scientific Officer); 12 of 13 low outliers (`< $3,011`) are part-time staff, with 1 anomalous `$2,400/yr` full-time record flagged.
- **Largest Manager vs. Employee Median Pay Gaps:** Cancer Prevention & Research Institute of Texas (**$115,065**), Ninth Court of Appeals (**$108,850**), and Teacher Retirement System (**$98,401**).

---

## Dataset
- **Source:** Texas Tribune Government Salaries Explorer (Texas State Comptroller public payroll records, 149,481 rows × 21 columns).
- **Download:** [salary.zip](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/salary.zip) *(excluded from repo due to 44 MB file size)*.

---

## Tech Stack
`Python` · `pandas` · `NumPy` · `scikit-learn` (`Pipeline`, `ColumnTransformer`, `TargetEncoder`, `GroupShuffleSplit`, `GroupKFold`, `GridSearchCV`, `HistGradientBoostingRegressor`, `Ridge`, `permutation_importance`) · `matplotlib`
