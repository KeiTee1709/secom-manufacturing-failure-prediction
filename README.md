# SECOM Manufacturing Failure Prediction

A leakage-safe machine learning project for predicting semiconductor
manufacturing process failures using the UCI SECOM dataset.

## Business Problem

The goal is to identify manufacturing samples at high risk of failure
before defective output escapes downstream quality controls.

In this project:

- `0` represents PASS.
- `1` represents FAIL.
- Failure recall is prioritized because a false negative means an
  actual FAIL sample is predicted as PASS.

The model is designed as an additional screening layer, not as a
replacement for an existing manufacturing quality gate.

## Dataset

Source: UCI Machine Learning Repository, SECOM dataset.

The raw dataset contains:

- 1,567 manufacturing samples
- 590 anonymized process measurement features
- 1,463 PASS samples
- 104 FAIL samples
- Measurements collected from July to October 2008
- 41,951 missing measurement values

FAIL represents approximately 6.6% of the dataset, creating a strongly
imbalanced classification problem.

## Validation Strategy

A time-ordered validation strategy was used instead of a random split.

The samples were sorted by timestamp and divided into:

- 60% training
- 20% validation
- 20% final holdout

This design better simulates deployment on future manufacturing data
and reduces temporal leakage risk.

All preprocessing steps were fitted only on the permitted training or
development period:

- High-missing feature identification
- Median imputation
- Variance-based feature selection
- Standard scaling

Validation and holdout data were only transformed.

## Preprocessing Pipeline

The final serialized scikit-learn pipeline contains:

1. Median imputation
2. VarianceThreshold with threshold `0.001`
3. StandardScaler
4. LogisticRegression with balanced class weights

Features with more than 80% missing values were identified outside the
pipeline using development data and removed consistently from future
inputs.

The final model used:

- 582 retained raw measurement columns
- 359 selected features after variance filtering
- Decision threshold `0.50`

## Models Evaluated

The following leakage-safe models were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- All-PASS majority-class baseline

Decision Tree and Random Forest did not generalize well to later time
periods.

Random Forest achieved perfect training performance but predicted every
validation sample as PASS at the default threshold, indicating severe
overfitting and possible temporal distribution shift.

Logistic Regression was selected as the final model.

## Final Holdout Results

The final model and threshold were locked before opening the holdout set.

Holdout set:

- 314 samples
- 297 PASS
- 17 FAIL

| Metric | Result |
|---|---:|
| Accuracy | 80.57% |
| Precision for FAIL | 10.71% |
| Recall for FAIL | 35.29% |
| F1 for FAIL | 16.44% |
| ROC-AUC | 68.49% |
| Inspection rate | 17.83% |

Confusion matrix:

| | Predicted PASS | Predicted FAIL |
|---|---:|---:|
| Actual PASS | 247 | 50 |
| Actual FAIL | 11 | 6 |

The final model detected 6 of 17 failures while sending approximately
17.8% of holdout samples to additional inspection.

## Business Interpretation

The model shows predictive signal above random ranking, but it is not
strong enough to replace an existing manufacturing quality gate.

The model may be useful as an additional screening layer:

- Detect approximately 35% of failures
- Require additional inspection for approximately 18% of samples
- Generate 50 false alarms on the final 314-sample holdout period

Threshold reduction was explored, but lower thresholds created large
false-alarm increases without consistent recall gains.

## Project Structure

```text
secom_project/
├── artifacts/
│   └── model/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── notebooks/
├── results/
├── src/
├── tests/
├── pyproject.toml
├── README.md
└── requirements.txt