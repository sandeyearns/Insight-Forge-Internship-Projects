# Diabetes Risk Prediction (Task 1)

This is my Project 1 for the Insight Forge Machine Learning Internship.
It predicts if a patient has diabetes or not using the Diabetes Prediction
Dataset from Kaggle (100,000 patient records).

## What the code does

1. Loads the data and checks it
2. Cleans the data (1 duplicate row removed)
3. Makes plots (EDA)
4. Scales the numbers and encodes the text columns
5. Splits the data 80/20 into train and test
6. Trains 2 models: Logistic Regression and Random Forest
7. Trains them again with class_weight="balanced", because only 8.5% of patients have diabetes
8. Checks the models with precision, recall, F1 and ROC-AUC

## How to run

1. Install the libraries:
   pip install pandas scikit-learn matplotlib seaborn
2. Keep the CSV file at dataset/diabetes_prediction_dataset.csv
3. Run this in the Project 1 folder:
   python pipeline.py

## What you get after running

- logs/pipeline_run_log.json - log of all 8 stages
- plots/ - the EDA plots

## Results (test set)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.64 | 0.19 | 0.29 | 0.85 |
| Random Forest | 0.59 | 0.21 | 0.31 | 0.82 |
| Logistic Regression (balanced) | 0.24 | 0.77 | 0.37 | 0.85 |
| Random Forest (balanced) | 0.42 | 0.38 | 0.40 | 0.82 |

Logistic Regression (balanced) is the best model. It finds 77% of the
diabetic patients. Precision is low, so it gives some false alarms, but
for health screening I think missing a patient is worse than a false alarm.

## Files

- pipeline.py - main script
- Diabetes_Risk_Prediction.ipynb - my notebook with the experiments
- Task 1 Report - the written report
- backend/ and frontend/ - extra app (not part of Task 1)

By Sandesh Subedi