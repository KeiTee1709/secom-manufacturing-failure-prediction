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

Source: [UCI Machine Learning Repository - SECOM Dataset](https://archive.ics.uci.edu/dataset/179/secom)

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
secom-manufacturing-failure-prediction/
├── artifacts/
│   └── model/
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── sample/
├── notebooks/
│   └── 09_drift_analysis.ipynb
├── results/
│   └── drift_report.csv
├── src/
│   ├── monitoring.py
│   └── drift.py
├── tests/
│   ├── test_monitoring.py
│   └── test_drift.py
├── pyproject.toml
├── run_validation.ps1
├── README.md
└── requirements.txt
```
## Notebook Status

The notebooks document both the exploratory process and the corrected
final workflow.

- `01_data_audit.ipynb`: raw-data quality and class-distribution audit
- `02_feature_selection.ipynb`: exploratory missing-value and variance analysis
- `03_modeling_baseline.ipynb`: exploratory Logistic Regression baseline
- `04_logistic_regression_v2.ipynb`: exploratory scaling experiment
- `05_decision_tree_baseline.ipynb`: exploratory Decision Tree experiment
- `06_leakage_safe_baselines.ipynb`: corrected leakage-safe baseline comparison
- `07_random_forest_baseline.ipynb`: Random Forest and overfitting analysis
- `08_final_holdout_evaluation.ipynb`: final model selection, holdout
  evaluation, and artifact serialization
- `09_drift_analysis.ipynb`: retrospective PSI analysis comparing the
  80% development period with the final 20% holdout period

Notebooks 03–05 are retained to document the experimentation history.
Their metrics are not reported as final results because preprocessing
was initially performed before the final time split.

The authoritative workflow begins in notebook 06 and is implemented in
the reusable modules under `src/`.

Key source modules:

- `src/data_loader.py`: loads raw measurements and labels
- `src/data_split.py`: creates the stable time-ordered split
- `src/preprocessing.py`: handles feature filtering and builds the model pipeline
- `src/evaluation.py`: calculates classification and business metrics
- `src/inference.py`: supports single-sample and in-memory batch inference
- `src/batch_inference.py`: runs CSV-based batch inference
- `src/monitoring.py`: generates operational and prediction-level batch summaries
- `src/drift.py`: calculates feature-level PSI, classifies drift severity,
  and generates multi-feature drift reports

## Installation

Create and activate a Python virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run Automated Tests

From the project root:

```powershell
python -m pytest -v
```

Expected result:

```text
45 passed
```

The test suite covers:

- Time ordering and feature-target alignment
- Training-only high-missing feature selection
- Missing-threshold boundary behavior
- Classification metric calculation
- Single-sample inference validation
- Vectorized batch inference
- CSV schema restoration and output generation
- Monitoring-summary calculations
- Probability and binary-prediction validation
- Monitoring JSON generation and contract validation
- PSI drift-level boundary classification
- Feature-level PSI calculation
- Missing-rate drift reporting
- Constant-feature and out-of-range handling
- Multi-feature drift-report generation
- Reference-artifact input validation
- Reference CSV and metadata generation
- SHA-256 integrity verification
- Model-version and feature-order verification
- End-to-end drift-analysis output generation
- Current-window schema mismatch rejection

## Windows Validation Workflow

The project includes a PowerShell validation workflow that runs:

1. The complete automated test suite
2. Single-sample inference
3. In-memory batch inference
4. CSV-based batch inference
5. Output-file validation

Run from the project root:

```powershell
powershell.exe `
    -NoProfile `
    -ExecutionPolicy Bypass `
    -File .\run_validation.ps1
```

Expected result:

```text
45 passed
Input samples: 10
Predicted failures: 3
Inspection rate: 30.00%
Monitoring summary validation passed.
Validation workflow completed successfully.
```
> **Security note:** Only execute repository scripts after reviewing
> their contents and in accordance with the security policies of the
> target environment.

The script returns exit code `0` only when all validation steps succeed.

## Single-Sample Inference

```python
from src.data_loader import load_secom_measurements
from src.inference import (
    load_model_artifacts,
    predict_single_sample,
)

measurements_df = load_secom_measurements()
raw_sample_df = measurements_df.iloc[[0]].copy()

fitted_pipeline, kept_columns, metadata = (
    load_model_artifacts()
)

result = predict_single_sample(
    raw_sample_df=raw_sample_df,
    fitted_pipeline=fitted_pipeline,
    kept_columns=kept_columns,
    metadata=metadata,
)

print(result)
```

Example output:

```python
{
    "failure_probability": 0.000115,
    "decision_threshold": 0.5,
    "prediction": 0,
    "prediction_label": "PASS",
}
```

## Batch Inference

A public ten-row SECOM sample is included at:

```text
data/sample/batch_input_10.csv
```

Run CSV-based batch inference:

```powershell
python -m src.batch_inference `
    --input data/sample/batch_input_10.csv `
    --output results/batch_predictions_10.csv `
    --summary-output results/batch_summary.json `
    --batch-id sample_batch_001
```

Expected summary:

```text
Input samples: 10
Predicted failures: 3
Inspection rate: 30.00%
```

The output CSV includes:

- `source_index`
- `failure_probability`
- `decision_threshold`
- `prediction`
- `prediction_label`

Generated batch outputs and runtime logs are excluded from Git.

## Batch Monitoring Summary

CSV batch inference also produces an operational monitoring summary in
JSON format.

The same batch-inference command also creates:

```text
results/batch_summary.json
```

Example monitoring summary:

```json
{
  "batch_id": "sample_batch_001",
  "model_version": "v1",
  "input_samples": 10,
  "predicted_failures": 3,
  "inspection_rate": 0.3,
  "mean_failure_probability": 0.3316,
  "p95_failure_probability": 0.9376,
  "runtime_seconds": 2.0018,
  "status": "success"
}
```

The summary provides operational and prediction-level monitoring:

- `input_samples`: number of input rows processed
- `predicted_failures`: samples sent to additional inspection
- `inspection_rate`: proportion of samples predicted as FAIL
- `mean_failure_probability`: average predicted risk in the batch
- `p95_failure_probability`: upper-tail predicted risk
- `runtime_seconds`: runtime is environment-dependent and will vary between executions.
- `status`: batch-processing status

This summary does not calculate Recall, Precision, or F1 because
ground-truth labels are not available during inference. Those metrics
must be calculated later when verified production labels become
available.

The monitoring summary is validated by the PowerShell workflow before
the workflow returns exit code `0`.

## Model Artifacts

The final model artifacts are stored under:

```text
artifacts/model/
```

Files:

- `secom_logistic_pipeline_v1.joblib`
- `secom_logistic_pipeline_v1_columns.json`
- `secom_logistic_pipeline_v1_metadata.json`

The serialized pipeline contains:

```text
Median imputation
→ variance filtering
→ standard scaling
→ Logistic Regression
```

The column artifact preserves the required raw feature schema and order.
The metadata artifact stores the decision threshold, model version, and
final holdout metrics.

The serialized pipeline was reloaded and verified to reproduce the same
failure probabilities and predictions.

## Retrospective Data Drift Analysis

A retrospective PSI analysis compared the 80% development period
containing 1,253 samples with the final 20% holdout period containing
314 samples. The analysis covered the 582 retained raw model features.

| Drift level | Features | Percentage |
|---|---:|---:|
| Low | 218 | 37.5% |
| Warning | 142 | 24.4% |
| High | 222 | 38.1% |

The version 1 drift-screening policy uses:
- 10 quantile-based bins learned only from the development reference period
- The same reference bin edges applied to the holdout period
- Infinite outer boundaries to retain current values outside the reference range
- `epsilon = 1e-6` to stabilize zero-proportion bins
- PSI below `0.10`: low
- PSI from `0.10` through `0.25`: warning
- PSI above `0.25`: high

The final reusable CLI and notebook produced matching results:
- Median PSI: `0.1686`
- Maximum PSI: `5.5061`
- Features requiring investigation: `242`
- Features with a large missing-rate shift: `52`

These thresholds are investigation heuristics, not universal
manufacturing limits.

The analysis detected substantial temporal input-distribution
differences. High-PSI features were not homogeneous: some showed large
missing-rate changes, while others showed changes in central tendency,
spread, range, or quantile-bin proportions.

PSI is used only as a screening and investigation metric. It does not
independently prove model-performance degradation, identify root cause,
or trigger automatic retraining.

The holdout period was used only for retrospective analysis after final
model evaluation. Drift results were not used to modify the model,
preprocessing pipeline, or decision threshold.

The complete feature-level report is available at:

```text
results/drift_report.csv
```

## Reusable Drift Analysis

Create the versioned development-reference artifact and the retained
holdout window:

```powershell
python -m scripts.create_drift_reference
```

This command generates:

```text
artifacts/drift/secom_reference_v1.csv
artifacts/drift/secom_reference_v1_metadata.json
data/sample/secom_holdout_314.csv
```

Run the verified drift-analysis workflow:

```powershell
python -m src.drift_analysis `
    --reference-data artifacts/drift/secom_reference_v1.csv `
    --reference-metadata artifacts/drift/secom_reference_v1_metadata.json `
    --current-data data/sample/secom_holdout_314.csv `
    --report-output results/drift_report_cli.csv `
    --summary-output results/drift_summary.json
```

The workflow verifies:

- Reference-file SHA-256 integrity
- Reference and model-version compatibility
- Feature count, schema, and column order
- Current-window schema and column order
- PSI configuration from reference metadata
- Drift-report and summary output generation

A high PSI value creates an investigation signal. It does not represent
a technical execution failure and does not trigger automatic retraining.

Generated reference and current-window CSV files are excluded from Git
because they can be reproduced from the public raw dataset.

## Limitations

- The dataset contains only 104 FAIL samples.
- Validation and holdout metrics are sensitive to a small number of
  minority-class outcomes.
- The process features are anonymized, limiting domain-based feature
  engineering.
- Temporal class-distribution changes were observed.
- Final failure recall remains too low for autonomous production use.
- The model should not replace an existing manufacturing quality gate.
- Probability calibration and walk-forward evaluation were not included
  in version 1.
- Linux and Docker runtime validation are not included in version 1.

## Future Work

- Walk-forward temporal evaluation
- Probability calibration
- Cost-sensitive threshold selection
- Production-window drift monitoring with persisted reference distributions
- Prediction-drift alerting across multiple batches
- Delayed-label performance monitoring
- Batch-processing performance measurement
- Linux runtime validation in an approved environment
- Docker packaging in an approved environment
- API-based inference service

## Data Source

The project uses the public
[UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom).

No company production data, credentials, internal source code, or
confidential information are included in this repository.