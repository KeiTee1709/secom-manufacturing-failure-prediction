import json
import pandas as pd
import pytest
from src.drift_analysis import run_drift_analysis
from src.reference_artifact import create_reference_artifact

def test_run_drift_analysis_writes_report_and_summary(
    tmp_path,
):
    reference_df = pd.DataFrame({
        0: [
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
        ],
        1: [
            10.0,
            11.0,
            12.0,
            13.0,
            14.0,
            15.0,
        ],
    })
    current_df = pd.DataFrame({
        0: [
            100.0,
            101.0,
            102.0,
        ],
        1: [
            10.0,
            11.0,
            12.0,
        ],
    })
    artifact_result = create_reference_artifact(
        reference_df=reference_df,
        output_directory=(
            tmp_path / "reference"
        ),
        reference_name="test_reference",
        reference_version="v1",
        model_version="v1",
        source_window=(
            "test_reference_window"
        ),
        feature_schema_file=(
            "test_columns.json"
        ),
        psi_bins=2,
    )
    current_path = (
        tmp_path / "current.csv"
    )
    report_path = (
        tmp_path / "drift_report.csv"
    )
    summary_path = (
        tmp_path / "drift_summary.json"
    )
    current_df.to_csv(
        current_path,
        index=False,
    )
    result = run_drift_analysis(
        reference_data_path=(
            artifact_result["data_path"]
        ),
        reference_metadata_path=(
            artifact_result[
                "metadata_path"
            ]
        ),
        current_data_path=current_path,
        report_output_path=report_path,
        summary_output_path=summary_path,
        expected_model_version="v1",
        expected_columns=[0, 1],
    )
    assert report_path.exists()
    assert summary_path.exists()
    report_df = pd.read_csv(
        report_path
    )
    with open(
        summary_path,
        "r",
        encoding="utf-8",
    ) as file:
        summary_json = json.load(file)
    assert len(report_df) == 2
    assert set(
        report_df["feature"].astype(int)
    ) == {
        0,
        1,
    }
    assert result["reference_name"] == (
        "test_reference"
    )
    assert result["reference_version"] == "v1"
    assert result["model_version"] == "v1"
    assert result["reference_samples"] == 6
    assert result["current_samples"] == 3
    assert result["evaluated_features"] == 2
    assert (
        result["low_drift_features"]
        + result["warning_drift_features"]
        + result["high_drift_features"]
        == 2
    )
    assert result["runtime_seconds"] >= 0.0
    assert result["status"] == "success"
    assert isinstance(
        result["requires_investigation"],
        bool,
    )
    assert (
        result["report_output_path"]
        == str(report_path.resolve())
    )
    assert (
        result["summary_output_path"]
        == str(summary_path.resolve())
    )
    assert summary_json["status"] == "success"
    assert (
        summary_json["evaluated_features"]
        == 2
    )
    assert (
        summary_json["reference_samples"]
        == 6
    )
    assert summary_json["current_samples"] == 3

def test_run_drift_analysis_rejects_current_schema_mismatch(
    tmp_path,
):
    reference_df = pd.DataFrame({
        0: [1.0, 2.0, 3.0],
        1: [4.0, 5.0, 6.0],
    })
    current_df = pd.DataFrame({
        1: [4.0, 5.0],
        0: [1.0, 2.0],
    })
    artifact_result = create_reference_artifact(
        reference_df=reference_df,
        output_directory=(
            tmp_path / "reference"
        ),
        reference_name="test_reference",
        reference_version="v1",
        model_version="v1",
        source_window="test_window",
        feature_schema_file="test_columns.json",
        psi_bins=2,
    )
    current_path = (
        tmp_path / "current.csv"
    )
    current_df.to_csv(
        current_path,
        index=False,
    )
    with pytest.raises(
        ValueError,
        match=(
            "current feature schema or order "
            "does not match model columns"
        ),
    ):
        run_drift_analysis(
            reference_data_path=(
                artifact_result["data_path"]
            ),
            reference_metadata_path=(
                artifact_result[
                    "metadata_path"
                ]
            ),
            current_data_path=current_path,
            report_output_path=(
                tmp_path / "report.csv"
            ),
            summary_output_path=(
                tmp_path / "summary.json"
            ),
            expected_model_version="v1",
            expected_columns=[0, 1],
        )