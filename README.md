# Credit Card Fraud Detection with Machine Learning

Detecting fraudulent card transactions in a highly imbalanced dataset, comparing **logistic regression, random forest and XGBoost**. Built in Python as part of my MSc in Artificial Intelligence (BSBI Berlin).

## Data

The widely used European credit card transactions dataset (`creditcard.csv`): **284,807 transactions**, of which only **492 (0.17%) are fraud**. Features `V1`–`V28` are anonymised PCA components, plus `Time` and `Amount`.

## Approach

1. **Exploratory analysis:** class balance, transaction amount distribution, correlation heatmap.
2. **Cleaning:** checked for missing values (none) and removed 1,081 duplicate rows.
3. **Scaling:** standardised `Time` and `Amount`.
4. **Imbalance handling:** SMOTE oversampling of the fraud class.
5. **Models:** logistic regression, random forest and XGBoost, each evaluated with a confusion matrix, classification report, F1 score and ROC-AUC.

## Results

| Model | F1 (fraud class) | ROC-AUC |
| --- | --- | --- |
| Logistic regression | 0.944 | 0.989 |
| Random forest | 0.9999 | 1.000 |
| XGBoost | 0.9996 | 1.000 |

### Important caveat

In this version, SMOTE is applied **before** the train/test split, so synthetic fraud cases built from the same original transactions appear in both training and test data. This leaks information and makes the tree models' near-perfect scores **over-optimistic**. Real-world performance would be lower.

**Planned fix:** split the data first, apply SMOTE to the training set only, and evaluate on the untouched, still-imbalanced test set using precision–recall AUC and recall on the fraud class, which matter most for fraud detection.

## Run it

1. Download `creditcard.csv` (Kaggle: *Credit Card Fraud Detection*, ULB) into the same folder as the notebook.
2. Install the requirements: `pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn`.
3. Open and run `Q1107702 Credit Card Fraud Detection using Machine Learning.ipynb`.

## Tech stack

Python · Pandas · NumPy · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · Matplotlib · Seaborn

---

**Author:** Pranav Kumar Amarnath · MSc Artificial Intelligence, BSBI Berlin · [LinkedIn](https://www.linkedin.com/in/pranav-kumar2804)
