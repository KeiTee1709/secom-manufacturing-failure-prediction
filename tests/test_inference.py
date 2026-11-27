import pandas as pd
import pytest
from src.data_loader import (
    load_secom_measurements,
)
from src.inference import (
    load_model_artifacts,
    predict_single_sample,
)

def test_predict_single_sample_returns_valid_output():
    measurements_df = load_secom_measurements()
    raw_sample_df = (
        measurements_df
        .iloc[[0]]
        .copy()
    )
    (
        fitted_pipeline,
        kept_columns,
        metadata,
    ) = load_model_artifacts()
    result = predict_single_sample(
        raw_sample_df=raw_sample_df,
        fitted_pipeline=fitted_pipeline,
        kept_columns=kept_columns,
        metadata=metadata,
    )
    assert set(result.keys()) == {
        "failure_probability",
        "decision_threshold",
        "prediction",
        "prediction_label",
    }
    assert (
        0.0
        <= result["failure_probability"]
        <= 1.0
    )
    assert result["decision_threshold"] == 0.5
    assert result["prediction"] in {0, 1}
    assert result["prediction_label"] in {
        "PASS",
        "FAIL",
    }
    expected_label = (
        "FAIL"
        if result["prediction"] == 1
        else "PASS"
    )
    assert (
        result["prediction_label"]
        == expected_label
    )

def test_predict_single_sample_rejects_multiple_rows():
    measurements_df = load_secom_measurements()
    raw_sample_df = (
        measurements_df
        .iloc[[0, 1]]
        .copy()
    )
    (
        fitted_pipeline,
        kept_columns,
        metadata,
    ) = load_model_artifacts()
    with pytest.raises(
        ValueError,
        match="raw_sample_df must contain exactly one row",
    ):
        predict_single_sample(
            raw_sample_df=raw_sample_df,
            fitted_pipeline=fitted_pipeline,
            kept_columns=kept_columns,
            metadata=metadata,
        )

def test_predict_single_sample_rejects_missing_column():
    measurements_df = load_secom_measurements()
    (
        fitted_pipeline,
        kept_columns,
        metadata,
    ) = load_model_artifacts()
    missing_column = kept_columns[0]
    raw_sample_df = (
        measurements_df
        .iloc[[0]]
        .drop(columns=[missing_column])
        .copy()
    )
    with pytest.raises(
        ValueError,
        match="raw_sample_df is missing required columns",
    ):
        predict_single_sample(
            raw_sample_df=raw_sample_df,
            fitted_pipeline=fitted_pipeline,
            kept_columns=kept_columns,
            metadata=metadata,
        )