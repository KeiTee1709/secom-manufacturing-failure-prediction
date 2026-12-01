import hashlib
import json
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path
import pandas as pd

def calculate_file_sha256(file_path):
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(
            f"file not found: {file_path}"
        )
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()

def create_reference_artifact(
    reference_df,
    output_directory,
    reference_name,
    reference_version,
    model_version,
    source_window,
    feature_schema_file,
    psi_bins=10,
    epsilon=1e-6,
    warning_threshold=0.10,
    high_threshold=0.25,
):
    validate_reference_artifact_inputs(
        reference_df=reference_df,
        output_directory=output_directory,
        reference_name=reference_name,
        reference_version=reference_version,
        model_version=model_version,
        source_window=source_window,
        feature_schema_file=feature_schema_file,
        psi_bins=psi_bins,
        epsilon=epsilon,
        warning_threshold=warning_threshold,
        high_threshold=high_threshold,
    )
    output_directory = Path(
        output_directory
    )
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )
    clean_reference_name = (
        reference_name.strip()
    )
    clean_reference_version = (
        reference_version.strip()
    )
    artifact_stem = (
        f"{clean_reference_name}_"
        f"{clean_reference_version}"
    )
    data_path = (
        output_directory
        / f"{artifact_stem}.csv"
    )
    metadata_path = (
        output_directory
        / f"{artifact_stem}_metadata.json"
    )
    reference_df.to_csv(
        data_path,
        index=False,
    )
    data_sha256 = calculate_file_sha256(
        data_path
    )
    metadata = {
        "reference_name": clean_reference_name,
        "reference_version": (
            clean_reference_version
        ),
        "model_version": (
            model_version.strip()
        ),
        "source_window": (
            source_window.strip()
        ),
        "sample_count": int(
            len(reference_df)
        ),
        "feature_count": int(
            reference_df.shape[1]
        ),
        "feature_schema_file": (
            feature_schema_file.strip()
        ),
        "psi_bins": int(
            psi_bins
        ),
        "epsilon": float(
            epsilon
        ),
        "warning_threshold": float(
            warning_threshold
        ),
        "high_threshold": float(
            high_threshold
        ),
        "created_at_utc": (
            datetime.now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        ),
        "data_file": data_path.name,
        "data_sha256": data_sha256,
    }
    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )
    return {
        "data_path": str(
            data_path.resolve()
        ),
        "metadata_path": str(
            metadata_path.resolve()
        ),
        "data_sha256": data_sha256,
    }

def validate_reference_artifact_inputs(
    reference_df,
    output_directory,
    reference_name,
    reference_version,
    model_version,
    source_window,
    feature_schema_file,
    psi_bins=10,
    epsilon=1e-6,
    warning_threshold=0.10,
    high_threshold=0.25,
):
    if not isinstance(
        reference_df,
        pd.DataFrame,
    ):
        raise TypeError(
            "reference_df must be a pandas DataFrame"
        )
    if reference_df.empty:
        raise ValueError(
            "reference_df must not be empty"
        )
    duplicate_columns = (
        reference_df.columns[
            reference_df.columns.duplicated()
        ]
        .tolist()
    )
    if duplicate_columns:
        raise ValueError(
            "reference_df contains duplicate columns: "
            f"{duplicate_columns}"
        )
    string_values = {
        "reference_name": reference_name,
        "reference_version": reference_version,
        "model_version": model_version,
        "source_window": source_window,
        "feature_schema_file": feature_schema_file,
    }
    for name, value in string_values.items():
        if (
            not isinstance(value, str)
            or not value.strip()
        ):
            raise ValueError(
                f"{name} must be a non-empty string"
            )
    if not isinstance(
        output_directory,
        (str, Path),
    ):
        raise TypeError(
            "output_directory must be a path-like value"
        )
    if not str(output_directory).strip():
        raise ValueError(
            "output_directory must not be empty"
        )
    if (
        isinstance(psi_bins, bool)
        or not isinstance(psi_bins, Integral)
    ):
        raise TypeError(
            "psi_bins must be an integer"
        )
    if psi_bins < 2:
        raise ValueError(
            "psi_bins must be at least 2"
        )
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, Real)
    ):
        raise TypeError(
            "epsilon must be a number"
        )
    if not 0 < epsilon < 1:
        raise ValueError(
            "epsilon must be between 0 and 1"
        )
    threshold_values = {
        "warning_threshold": warning_threshold,
        "high_threshold": high_threshold,
    }
    for name, value in threshold_values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
        ):
            raise TypeError(
                f"{name} must be a number"
            )
    if warning_threshold < 0:
        raise ValueError(
            "warning_threshold must not be negative"
        )
    if high_threshold <= warning_threshold:
        raise ValueError(
            "high_threshold must be greater than "
            "warning_threshold"
        )

def verify_reference_artifact(
    data_path,
    metadata_path,
    expected_model_version=None,
    expected_columns=None,
):
    data_path = Path(data_path)
    metadata_path = Path(metadata_path)
    if not data_path.is_file():
        raise FileNotFoundError(
            f"reference data file not found: {data_path}"
        )
    if not metadata_path.is_file():
        raise FileNotFoundError(
            "reference metadata file not found: "
            f"{metadata_path}"
        )
    with open(
        metadata_path,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)
    required_metadata_fields = {
        "reference_name",
        "reference_version",
        "model_version",
        "source_window",
        "sample_count",
        "feature_count",
        "feature_schema_file",
        "psi_bins",
        "epsilon",
        "warning_threshold",
        "high_threshold",
        "created_at_utc",
        "data_file",
        "data_sha256",
    }
    missing_fields = (
        required_metadata_fields
        - set(metadata)
    )
    if missing_fields:
        raise ValueError(
            "reference metadata is missing fields: "
            f"{sorted(missing_fields)}"
        )
    if metadata["data_file"] != data_path.name:
        raise ValueError(
            "reference metadata data_file does not "
            "match the provided data file"
        )
    actual_hash = calculate_file_sha256(
        data_path
    )
    if actual_hash != metadata["data_sha256"]:
        raise ValueError(
            "reference data SHA-256 mismatch"
        )
    reference_df = pd.read_csv(
        data_path
    )
    reference_df.columns = [
        int(column)
        if str(column).lstrip("-").isdigit()
        else column
        for column in reference_df.columns
    ]
    if len(reference_df) != metadata["sample_count"]:
        raise ValueError(
            "reference sample count does not "
            "match metadata"
        )
    if (
        reference_df.shape[1]
        != metadata["feature_count"]
    ):
        raise ValueError(
            "reference feature count does not "
            "match metadata"
        )
    if (
        expected_model_version is not None
        and metadata["model_version"]
        != expected_model_version
    ):
        raise ValueError(
            "reference model version does not "
            "match expected model version"
        )
    if expected_columns is not None:
        expected_columns = list(
            expected_columns
        )
        actual_columns = (
            reference_df.columns.tolist()
        )
        if actual_columns != expected_columns:
            raise ValueError(
                "reference feature schema or order "
                "does not match expected columns"
            )
    return (
        reference_df,
        metadata,
    )