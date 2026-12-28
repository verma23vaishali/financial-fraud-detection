# Financial Transaction Fraud Detection

[![Tests](https://github.com/verma23vaishali/financial-fraud-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/verma23vaishali/financial-fraud-detection/actions/workflows/tests.yml)

A Python pipeline that scores card transactions for fraud risk, with a class-weighted Random Forest, SQL analysis and automated tests.

**[Read the full documentation](financial-fraud-detection/README.md)**

## Key results

| Measure | Result |
|---|---|
| Transactions | 5,492 (492 fraud, 9.0%) |
| PR-AUC | 0.931 |
| ROC-AUC | 0.985 |
| Precision | 95.4% |
| Recall | 84.7% (83 of 98 fraud cases) |

Model metrics are from a held-out 20% test set. The data is a small sample with a higher fraud rate than real transaction streams, so results would differ in production.

## What it does

- Validates the data and engineers time and amount features
- Trains a class-weighted Random Forest to handle the class imbalance
- Assigns each transaction a low, medium or high risk level
- Includes SQL queries for fraud by amount and hour

## Run it

```bash
git clone https://github.com/verma23vaishali/financial-fraud-detection.git
cd financial-fraud-detection/financial-fraud-detection
pip install -r requirements.txt
python src/train_model.py
```
