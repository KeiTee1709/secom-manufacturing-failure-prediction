import json
import numpy as np
import joblib
import pandas as pd
from src.config import (
    MODEL_PATH,
    MODEL_COLUMNS_PATH,
    MODEL_METADATA_PATH,
)

def load_model_artifacts(
    model_path=MODEL_PATH,
    columns_path=MODEL_COLUMNS_PATH,
    metadata_path=MODEL_METADATA_PATH,
):
    fitted_pipeline = joblib.load(
        model_path
    )
    with open(
        columns_path,
        "r",
        encoding="utf-8",
    ) as file:
        kept_columns = json.load(file)
    with open(
        metadata_path,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)
    return (
        fitted_pipeline,
        kept_columns,
        metadata,
    )

def predict_single_sample(
    raw_sample_df,
    fitted_pipeline,
    kept_columns,
    metadata,
):
    if not isinstance(raw_sample_df, pd.DataFrame):
        raise TypeError("raw_sample_df must be a pandas DataFrame")
    if len(raw_sample_df) != 1:
        raise ValueError("raw_sample_df must contain exactly one row")
    missing_columns = [
        column
        for column in kept_columns
        if column not in raw_sample_df.columns
    ]
    if missing_columns:
        raise ValueError(
            "raw_sample_df is missing required columns: "
            f"{missing_columns}"
        )
    model_input_df = (
        raw_sample_df
        .loc[:, kept_columns]
        .copy()
    )
    model_classes = (
        fitted_pipeline
        .named_steps["model"]
        .classes_
    )
    fail_class_positions = [
        index
        for index, class_value in enumerate(model_classes)
        if class_value == 1
    ]
    if len(fail_class_positions) != 1:
        raise ValueError(
            "fitted model must contain FAIL class 1"
        )
    fail_class_index = fail_class_positions[0]
    failure_probability = float(
        fitted_pipeline.predict_proba(
            model_input_df
        )[0, fail_class_index]
    )
    if "decision_threshold" not in metadata:
        raise ValueError(
            "metadata must contain decision_threshold"
        )
    decision_threshold = float(
        metadata["decision_threshold"]
    )
    prediction = int(
        failure_probability
        >= decision_threshold
    )
    prediction_label = (
        "FAIL"
        if prediction == 1
        else "PASS"
    )
    return {
        "failure_probability": failure_probability,
        "decision_threshold": decision_threshold,
        "prediction": prediction,
        "prediction_label": prediction_label,
    }

def predict_batch(
    raw_samples_df,
    fitted_pipeline,
    kept_columns,
    metadata,
):
    if not isinstance(
        raw_samples_df,
        pd.DataFrame,
    ):
        raise TypeError(
            "raw_samples_df must be a pandas DataFrame"
        )
    if raw_samples_df.empty:
        raise ValueError(
            "raw_samples_df must not be empty"
        )
    kept_columns = [
        int(column)
        for column in kept_columns
    ]
    missing_columns = [
        column
        for column in kept_columns
        if column not in raw_samples_df.columns
    ]
    if missing_columns:
        raise ValueError(
            "raw_samples_df is missing required columns: "
            f"{missing_columns}"
        )
    model_input_df = (
        raw_samples_df
        .loc[:, kept_columns]
        .copy()
    )
    if "model" not in fitted_pipeline.named_steps:
        raise ValueError(
            "fitted_pipeline must contain a model step"
        )
    model_classes = (
        fitted_pipeline
        .named_steps["model"]
        .classes_
    )
    fail_class_positions = [
        index
        for index, class_value in enumerate(
            model_classes
        )
        if class_value == 1
    ]
    if len(fail_class_positions) != 1:
        raise ValueError(
            "fitted model must contain "
            "exactly one FAIL class 1"
        )
    fail_class_index = (
        fail_class_positions[0]
    )
    failure_probabilities = (
        fitted_pipeline
        .predict_proba(model_input_df)[
            :,
            fail_class_index,
        ]
    )
    if "decision_threshold" not in metadata:
        raise ValueError(
            "metadata must contain "
            "decision_threshold"
        )
    decision_threshold = float(
        metadata["decision_threshold"]
    )
    if not 0 <= decision_threshold <= 1:
        raise ValueError(
            "decision_threshold must be "
            "between 0 and 1"
        )
    predictions = (
        failure_probabilities
        >= decision_threshold
    ).astype(int)
    prediction_labels = np.where(
        predictions == 1,
        "FAIL",
        "PASS",
    )
    result_df = pd.DataFrame(
        {
            "failure_probability": (
                failure_probabilities
            ),
            "decision_threshold": (
                decision_threshold
            ),
            "prediction": predictions,
            "prediction_label": (
                prediction_labels
            ),
        },
        index=raw_samples_df.index,
    )
    return result_df

if __name__ == "__main__":
    from src.data_loader import (
        load_secom_measurements,
    )
    (
        fitted_pipeline,
        kept_columns,
        metadata,
    ) = load_model_artifacts()
    measurements_df = load_secom_measurements()
    raw_sample_df = (
        measurements_df
        .iloc[[0]]
        .copy()
    )
    result = predict_single_sample(
        raw_sample_df=raw_sample_df,
        fitted_pipeline=fitted_pipeline,
        kept_columns=kept_columns,
        metadata=metadata,
    )
    batch_samples_df = (
        measurements_df
        .iloc[:10]
        .copy()
    )
    batch_result_df = predict_batch(
        raw_samples_df=batch_samples_df,
        fitted_pipeline=fitted_pipeline,
        kept_columns=kept_columns,
        metadata=metadata,
    )
    print(
        "Pipeline type:",
        type(fitted_pipeline),
    )
    print(
        "Required raw columns:",
        len(kept_columns),
    )
    print(
        "Decision threshold:",
        metadata["decision_threshold"],
    )
    print(result)
    print("\nBatch inference result:")
    print(batch_result_df)
    print(
        "\nPredicted FAIL count:",
        batch_result_df["prediction"].sum(),
    )