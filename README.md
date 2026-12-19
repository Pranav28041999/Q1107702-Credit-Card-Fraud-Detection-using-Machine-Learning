# Credit Card Fraud Detection with Machine Learning

Detecting fraudulent card transactions in a highly imbalanced dataset, comparing **logistic regression, random forest and XGBoost**. Built in Python as part of my MSc in Artificial Intelligence (BSBI Berlin).

## Data

The widely used European credit card transactions dataset (`creditcard.csv`): **284,807 transactions**, of which only **492 (0.17%) are fraud**. Features `V1`–`V28` are anonymised PCA components, plus `Time` and `Amount`.

## Approach

1. **Exploratory analysis:** class balance, transaction amount distribution, correlation heatmap.
2. **Cleaning:** checked for missing values (none) and removed 1,081 duplicate rows.
3. **Leakage-free split:** stratified 70/30 train/test split *first*, so the test set keeps the real 0.17% fraud rate.
4. **Scaling:** `Time` and `Amount` standardised with a scaler fitted on the training set only.
5. **Imbalance handling:** SMOTE oversampling applied to the **training set only**.
6. **Models:** logistic regression, random forest and XGBoost, evaluated on the untouched test set with a confusion matrix, precision, recall, F1, ROC-AUC and **PR-AUC**. PR-AUC is the key metric for rare-event problems like fraud.

## Results

*Version 2 results will be added after the corrected notebook is re-run.*

### What changed from version 1, and why

The first version applied SMOTE to the whole dataset **before** splitting it, so synthetic fraud cases built from the same original transactions ended up in both the training and the test data. That leaked information and produced unrealistically perfect scores (random forest F1 0.9999, ROC-AUC 1.000). Version 2 splits first, fits the scaler and SMOTE on the training data only, and tests on real, imbalanced data, so the scores reflect how the models would perform on new transactions.

## Run it

1. Download `creditcard.csv` (Kaggle: *Credit Card Fraud Detection*, ULB) into the same folder as the notebook.
2. Install the requirements: `pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn`.
3. Open and run `Q1107702 Credit Card Fraud Detection using Machine Learning.ipynb`.

## Tech stack

Python · Pandas · NumPy · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · Matplotlib · Seaborn

---

**Author:** Pranav Kumar Amarnath · MSc Artificial Intelligence, BSBI Berlin · [LinkedIn](https://www.linkedin.com/in/pranav-kumar2804)
