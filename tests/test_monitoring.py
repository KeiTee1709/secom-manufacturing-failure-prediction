import numpy as np
import pandas as pd
import pytest

from src.monitoring import (
    summarize_prediction_batch,
)

def create_prediction_df():
    return pd.DataFrame({
        "failure_probability": [
            0.10,
            0.20,
            0.80,
            0.90,
        ],
        "decision_threshold": [
            0.50,
            0.50,
            0.50,
            0.50,
        ],
        "prediction": [
            0,
            0,
            1,
            1,
        ],
        "prediction_label": [
            "PASS",
            "PASS",
            "FAIL",
            "FAIL",
        ],
    })

def test_summarize_prediction_batch_returns_correct_summary():
    prediction_df = create_prediction_df()
    summary = summarize_prediction_batch(
        prediction_df=prediction_df,
        runtime_seconds=1.25,
        model_version="v1",
        batch_id="batch_001",
    )
    assert summary["batch_id"] == "batch_001"
    assert summary["model_version"] == "v1"
    assert summary["input_samples"] == 4
    assert summary["predicted_failures"] == 2
    assert summary["inspection_rate"] == 0.5
    assert summary[
        "mean_failure_probability"
    ] == 0.5
    assert np.isclose(
        summary["p95_failure_probability"],
        0.885,
    )
    assert summary["runtime_seconds"] == 1.25
    assert summary["status"] == "success"

def test_summarize_prediction_batch_rejects_empty_dataframe():
    empty_df = pd.DataFrame(
        columns=[
            "failure_probability",
            "decision_threshold",
            "prediction",
            "prediction_label",
        ]
    )
    with pytest.raises(
        ValueError,
        match="prediction_df must not be empty",
    ):
        summarize_prediction_batch(
            prediction_df=empty_df,
            runtime_seconds=1.0,
            model_version="v1",
            batch_id="batch_001",
        )

def test_summarize_prediction_batch_rejects_missing_column():
    prediction_df = (
        create_prediction_df()
        .drop(columns=["failure_probability"])
    )
    with pytest.raises(
        ValueError,
        match="prediction_df is missing required columns",
    ):
        summarize_prediction_batch(
            prediction_df=prediction_df,
            runtime_seconds=1.0,
            model_version="v1",
            batch_id="batch_001",
        )

def test_summarize_prediction_batch_rejects_negative_runtime():
    prediction_df = create_prediction_df()
    with pytest.raises(
        ValueError,
        match="runtime_seconds must not be negative",
    ):
        summarize_prediction_batch(
            prediction_df=prediction_df,
            runtime_seconds=-0.1,
            model_version="v1",
            batch_id="batch_001",
        )

def test_summarize_prediction_batch_rejects_invalid_probability():
    prediction_df = create_prediction_df()
    prediction_df.loc[
        0,
        "failure_probability",
    ] = 1.20
    with pytest.raises(
        ValueError,
        match="failure_probability must be between 0 and 1",
    ):
        summarize_prediction_batch(
            prediction_df=prediction_df,
            runtime_seconds=1.0,
            model_version="v1",
            batch_id="batch_001",
        )

def test_summarize_prediction_batch_rejects_non_binary_prediction():
    prediction_df = create_prediction_df()
    prediction_df.loc[
        0,
        "prediction",
    ] = 2
    with pytest.raises(
        ValueError,
        match="prediction must contain only 0 and 1",
    ):
        summarize_prediction_batch(
            prediction_df=prediction_df,
            runtime_seconds=1.0,
            model_version="v1",
            batch_id="batch_001",
        )