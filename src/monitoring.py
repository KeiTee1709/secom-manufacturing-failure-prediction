import pandas as pd
from numbers import Real

REQUIRED_PREDICTION_COLUMNS = [
    "failure_probability",
    "decision_threshold",
    "prediction",
    "prediction_label",
]

def summarize_prediction_batch(
    prediction_df,
    runtime_seconds,
    model_version,
    batch_id,
):
    if not isinstance(
        prediction_df,
        pd.DataFrame,
    ):
        raise TypeError(
            "prediction_df must be a pandas DataFrame"
        )
    if prediction_df.empty:
        raise ValueError(
            "prediction_df must not be empty"
        )
    missing_columns = [
        column
        for column in REQUIRED_PREDICTION_COLUMNS
        if column not in prediction_df.columns
    ]
    if missing_columns:
        raise ValueError(
            "prediction_df is missing required columns: "
            f"{missing_columns}"
        )
    if isinstance(runtime_seconds, bool):
        raise ValueError("runtime_seconds must be a number")
    if (
        isinstance(runtime_seconds, bool)
        or not isinstance(runtime_seconds, Real)
    ):
        raise TypeError(
            "runtime_seconds must be a number"
        )
    if runtime_seconds < 0:
        raise ValueError(
            "runtime_seconds must not be negative"
        )
    if (
        not isinstance(model_version, str)
        or not model_version.strip()
    ):
        raise ValueError(
            "model_version must be a non-empty string"
        )
    if (
        not isinstance(batch_id, str)
        or not batch_id.strip()
    ):
        raise ValueError(
            "batch_id must be a non-empty string"
        )
    if prediction_df[
        "failure_probability"
    ].isna().any():
        raise ValueError(
            "failure_probability must not contain missing values"
        )
    if not prediction_df[
        "failure_probability"
    ].between(
        0.0,
        1.0,
    ).all():
        raise ValueError(
            "failure_probability must be between 0 and 1"
        )
    invalid_predictions = set(
        prediction_df["prediction"].unique()
    ) - {0, 1}
    if invalid_predictions:
        raise ValueError(
            "prediction must contain only 0 and 1"
        )
    input_samples = len(
        prediction_df
    )
    predicted_failures = int(
        prediction_df["prediction"].sum()
    )
    inspection_rate = float(
        prediction_df["prediction"].mean()
    )
    mean_failure_probability = float(
        prediction_df[
            "failure_probability"
        ].mean()
    )
    p95_failure_probability = float(
        prediction_df[
            "failure_probability"
        ].quantile(0.95)
    )
    return {
        "batch_id": batch_id.strip(),
        "model_version": model_version.strip(),
        "input_samples": int(
            input_samples
        ),
        "predicted_failures": (
            predicted_failures
        ),
        "inspection_rate": inspection_rate,
        "mean_failure_probability": (
            mean_failure_probability
        ),
        "p95_failure_probability": (
            p95_failure_probability
        ),
        "runtime_seconds": float(
            runtime_seconds
        ),
        "status": "success",
    }
