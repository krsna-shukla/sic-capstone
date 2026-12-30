# Breast Tumour Classification using Machine Learning

Samsung Innovation Campus capstone project.

**Educational demo only. This is not a medical diagnostic tool.**

## Problem
Predict whether a breast tumour is benign or malignant from 30 measurements of cell nuclei.

## Dataset
Breast Cancer Wisconsin (Diagnostic), included with scikit-learn: 569 samples (212 malignant, 357 benign).

## Method
1. Stratified 80/20 train-test split
2. Compare Logistic Regression, SVM and Random Forest with 5-fold cross-validation on the training data
3. Evaluate the best model once on the test data

## Results
| Model | Cross-validation accuracy |
|---|---|
| Logistic Regression | 97.4% |
| SVM | 97.1% |
| Random Forest | 96.3% |

Logistic Regression on the test set: 96.5% accuracy, 92.9% malignant recall (39 of 42 detected).

![Confusion matrix](confusion_matrix.png)

## Run
```
pip install -r requirements.txt
python capstone.py
```

## Limitations
Small dataset and no clinical validation.
