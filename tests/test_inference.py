import pandas as pd
import pytest
from src.data_loader import (
    load_secom_measurements,
)
from src.inference import (
    load_model_artifacts,
    predict_single_sample,
    predict_batch,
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

def test_predict_batch_returns_valid_output():
    measurements_df = load_secom_measurements()
    raw_samples_df = (
        measurements_df
        .iloc[:10]
        .copy()
    )
    (
        fitted_pipeline,
        kept_columns,
        metadata,
    ) = load_model_artifacts()
    result_df = predict_batch(
        raw_samples_df=raw_samples_df,
        fitted_pipeline=fitted_pipeline,
        kept_columns=kept_columns,
        metadata=metadata,
    )
    assert result_df.shape == (10, 4)
    assert result_df.columns.tolist() == [
        "failure_probability",
        "decision_threshold",
        "prediction",
        "prediction_label",
    ]
    assert result_df.index.equals(
        raw_samples_df.index
    )
    assert result_df[
        "failure_probability"
    ].between(
        0.0,
        1.0,
    ).all()
    assert (
        result_df["decision_threshold"]
        == metadata["decision_threshold"]
    ).all()
    assert set(
        result_df["prediction"].unique()
    ).issubset({
        0,
        1,
    })
    assert set(
        result_df[
            "prediction_label"
        ].unique()
    ).issubset({
        "PASS",
        "FAIL",
    })
    expected_labels = (
        result_df["prediction"]
        .map({
            0: "PASS",
            1: "FAIL",
        })
    )
    assert result_df[
        "prediction_label"
    ].equals(
        expected_labels
    )

def test_predict_batch_rejects_empty_dataframe():
    (
        fitted_pipeline,
        kept_columns,
        metadata,
    ) = load_model_artifacts()
    empty_df = pd.DataFrame(
        columns=kept_columns
    )
    with pytest.raises(
        ValueError,
        match="raw_samples_df must not be empty",
    ):
        predict_batch(
            raw_samples_df=empty_df,
            fitted_pipeline=fitted_pipeline,
            kept_columns=kept_columns,
            metadata=metadata,
        )