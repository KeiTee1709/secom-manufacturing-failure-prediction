import pandas as pd
import pytest
import json
from pathlib import Path
from src.reference_artifact import (
    calculate_file_sha256,
    create_reference_artifact,
    validate_reference_artifact_inputs,
    verify_reference_artifact,
)

def create_test_reference_artifact(
    tmp_path,
):
    reference_df = pd.DataFrame({
        0: [
            1.0,
            2.0,
            3.0,
        ],
        1: [
            4.0,
            5.0,
            6.0,
        ],
    })
    result = create_reference_artifact(
        reference_df=reference_df,
        output_directory=tmp_path,
        reference_name="secom_reference",
        reference_version="v1",
        model_version="v1",
        source_window="development_80_percent",
        feature_schema_file=(
            "secom_logistic_pipeline_v1_columns.json"
        ),
    )
    return reference_df, result

def validate_with_defaults(
    reference_df,
    **overrides,
):
    arguments = {
        "reference_df": reference_df,
        "output_directory": "artifacts/drift",
        "reference_name": "secom_reference",
        "reference_version": "v1",
        "model_version": "v1",
        "source_window": "development_80_percent",
        "feature_schema_file": (
            "secom_logistic_pipeline_v1_columns.json"
        ),
        "psi_bins": 10,
        "epsilon": 1e-6,
        "warning_threshold": 0.10,
        "high_threshold": 0.25,
    }
    arguments.update(overrides)
    return validate_reference_artifact_inputs(**arguments)

def test_validate_reference_artifact_inputs_accepts_valid_input():
    reference_df = pd.DataFrame({
        0: [1.0, 2.0],
        1: [3.0, 4.0],
    })
    result = validate_with_defaults(
        reference_df
    )
    assert result is None

def test_validate_reference_artifact_inputs_rejects_empty_dataframe():
    reference_df = pd.DataFrame()
    with pytest.raises(
        ValueError,
        match="reference_df must not be empty",
    ):
        validate_with_defaults(
            reference_df
        )

def test_validate_reference_artifact_inputs_rejects_duplicate_columns():
    reference_df = pd.DataFrame(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ],
        columns=[
            "feature_1",
            "feature_1",
        ],
    )
    with pytest.raises(
        ValueError,
        match=(
            "reference_df contains duplicate columns"
        ),
    ):
        validate_with_defaults(
            reference_df
        )

def test_validate_reference_artifact_inputs_rejects_empty_model_version():
    reference_df = pd.DataFrame({
        0: [1.0, 2.0],
    })
    with pytest.raises(
        ValueError,
        match=(
            "model_version must be a non-empty string"
        ),
    ):
        validate_with_defaults(
            reference_df,
            model_version="   ",
        )

def test_validate_reference_artifact_inputs_rejects_invalid_threshold_order():
    reference_df = pd.DataFrame({
        0: [1.0, 2.0],
    })
    with pytest.raises(
        ValueError,
        match=(
            "high_threshold must be greater than "
            "warning_threshold"
        ),
    ):
        validate_with_defaults(
            reference_df,
            warning_threshold=0.25,
            high_threshold=0.10,
        )

def test_create_reference_artifact_writes_csv_and_metadata(
    tmp_path,
):
    reference_df = pd.DataFrame({
        0: [
            1.0,
            2.0,
            3.0,
        ],
        1: [
            4.0,
            5.0,
            6.0,
        ],
    })
    result = create_reference_artifact(
        reference_df=reference_df,
        output_directory=tmp_path,
        reference_name="secom_reference",
        reference_version="v1",
        model_version="v1",
        source_window="development_80_percent",
        feature_schema_file=(
            "secom_logistic_pipeline_v1_columns.json"
        ),
    )
    data_path = Path(
        result["data_path"]
    )
    metadata_path = Path(
        result["metadata_path"]
    )
    assert data_path.exists()
    assert metadata_path.exists()
    reloaded_reference_df = pd.read_csv(
        data_path
    )
    assert reloaded_reference_df.shape == (
        3,
        2,
    )
    with open(
        metadata_path,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)
    assert metadata["reference_name"] == (
        "secom_reference"
    )
    assert metadata["reference_version"] == "v1"
    assert metadata["model_version"] == "v1"
    assert metadata["sample_count"] == 3
    assert metadata["feature_count"] == 2
    assert metadata["psi_bins"] == 10
    assert metadata["epsilon"] == 1e-6
    assert metadata["warning_threshold"] == 0.10
    assert metadata["high_threshold"] == 0.25
    assert (
        metadata["data_file"]
        == data_path.name
    )
    calculated_hash = calculate_file_sha256(
        data_path
    )
    assert (
        metadata["data_sha256"]
        == calculated_hash
        == result["data_sha256"]
    )
    assert metadata[
        "created_at_utc"
    ].endswith("Z")

def test_verify_reference_artifact_returns_valid_data(
    tmp_path,
):
    reference_df, result = (
        create_test_reference_artifact(
            tmp_path
        )
    )
    (
        verified_df,
        metadata,
    ) = verify_reference_artifact(
        data_path=result["data_path"],
        metadata_path=result["metadata_path"],
        expected_model_version="v1",
        expected_columns=[0, 1],
    )
    pd.testing.assert_frame_equal(
        verified_df,
        reference_df,
    )
    assert metadata["model_version"] == "v1"

def test_verify_reference_artifact_rejects_hash_mismatch(
    tmp_path,
):
    _, result = create_test_reference_artifact(
        tmp_path
    )
    data_path = Path(
        result["data_path"]
    )
    with open(
        data_path,
        "a",
        encoding="utf-8",
    ) as file:
        file.write("\n999,999")
    with pytest.raises(
        ValueError,
        match="reference data SHA-256 mismatch",
    ):
        verify_reference_artifact(
            data_path=data_path,
            metadata_path=(
                result["metadata_path"]
            ),
        )

def test_verify_reference_artifact_rejects_model_version_mismatch(
    tmp_path,
):
    _, result = create_test_reference_artifact(
        tmp_path
    )
    with pytest.raises(
        ValueError,
        match=(
            "reference model version does not "
            "match expected model version"
        ),
    ):
        verify_reference_artifact(
            data_path=result["data_path"],
            metadata_path=(
                result["metadata_path"]
            ),
            expected_model_version="v2",
        )

def test_verify_reference_artifact_rejects_feature_order_mismatch(
    tmp_path,
):
    _, result = create_test_reference_artifact(
        tmp_path
    )
    with pytest.raises(
        ValueError,
        match=(
            "reference feature schema or order "
            "does not match expected columns"
        ),
    ):
        verify_reference_artifact(
            data_path=result["data_path"],
            metadata_path=(
                result["metadata_path"]
            ),
            expected_columns=[
                1,
                0,
            ],
        )