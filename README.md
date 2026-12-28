# Credit-card-fraud-detection
Machine learning-based credit card fraud detection system with a Streamlit web application for real-time transaction risk prediction.
Note: The raw 470 MB transaction dataset used in this project is not uploaded due to GitHub file size limits. You can download the dataset directly from (https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset?resource=download).

# Financial Transaction Fraud Analysis (EDA & Feature Engineering)

An exploratory data analysis (EDA) and initial feature engineering notebook in Python for detecting fraudulent financial transactions on a large-scale dataset (`6,362,620` rows, `11` original columns).

## Overview

Financial fraud datasets are heavily imbalanced, making raw accuracy misleading. This notebook inspects schema and data quality, quantifies fraud prevalence across transaction types, examines transaction amount distributions, and derives balance-delta features to capture account-level anomalies.

## Key Findings

- **Dataset Scale & Completeness:** `6,362,620` transactions across `11` columns with `0` missing values (`534.0 MB` in-memory footprint).
- **Severe Class Imbalance:** Only `8,213` transactions are labeled as fraud (`isFraud == 1`), representing **0.13%** (`0.00129`) of the dataset.
- **System Flag Gap:** `isFlaggedFraud == 1` occurs in only `16` records, showing that legacy rule-based flagging catches a tiny fraction of fraud.
- **Fraud Concentration by Type:** Fraud rates are concentrated in `TRANSFER` (`~0.007688`) and `CASH_OUT` (`~0.001840`), while `CASH_IN`, `DEBIT`, and `PAYMENT` show `0.000000` in this analysis.
- **Amount Distribution:** Transaction amounts are strongly right-skewed (`mean`: `179,861`, `median`: `74,871`, `max`: `92,445,516`), inspected using a `log1p` histogram and a `< 50,000` boxplot comparison.
- **Balance Discrepancies:** Engineered `balanceDiffOrig` and `balanceDiffDest`; `1,399,253` rows have `balanceDiffOrig < 0` (originator balance increased after the transaction).

## Dataset Schema

| Column | Type | Description |
| :--- | :--- | :--- |
| `step` | `int64` | Time step of the transaction |
| `type` | `str` | Transaction category (`PAYMENT`, `TRANSFER`, `CASH_OUT`, `CASH_IN`, `DEBIT`) |
| `amount` | `float64` | Transaction amount |
| `nameOrig` | `str` | Originator account ID |
| `oldbalanceOrg` | `float64` | Originator balance before transaction |
| `newbalanceOrig` | `float64` | Originator balance after transaction |
| `nameDest` | `str` | Destination account ID |
| `oldbalanceDest` | `float64` | Destination balance before transaction |
| `newbalanceDest` | `float64` | Destination balance after transaction |
| `isFraud` | `int64` | Target fraud label (`0` = legitimate, `1` = fraudulent) |
| `isFlaggedFraud` | `int64` | Legacy high-value fraud flag |

### Engineered Features
- `balanceDiffOrig`: `oldbalanceOrg - newbalanceOrig`
- `balanceDiffDest`: `newbalanceDest - oldbalanceDest`

## Tech Stack

- **Python** (`pandas`, `numpy`)
- **Visualization** (`matplotlib`, `seaborn`)
- **Environment** Jupyter / VS Code

## Project Structure

```text
.
├── fraud_eda.ipynb        # Main EDA and feature engineering notebook
├── README.md
└── data/                  # Place AIML_Dataset.csv here (gitignored)
