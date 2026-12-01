import argparse
import json
from pathlib import Path
from time import perf_counter
import pandas as pd
from src.drift import generate_drift_report
from src.inference import load_model_artifacts
from src.reference_artifact import (
    verify_reference_artifact,
)

def run_drift_analysis(
    reference_data_path,
    reference_metadata_path,
    current_data_path,
    report_output_path,
    summary_output_path,
    expected_model_version=None,
    expected_columns=None,
):
    reference_data_path = Path(
        reference_data_path
    )
    reference_metadata_path = Path(
        reference_metadata_path
    )
    current_data_path = Path(
        current_data_path
    )
    report_output_path = Path(
        report_output_path
    )
    summary_output_path = Path(
        summary_output_path
    )
    if not current_data_path.is_file():
        raise FileNotFoundError(
            "current data file not found: "
            f"{current_data_path}"
        )
    if (
            expected_model_version is None
            or expected_columns is None
    ):
        (
            _,
            model_columns,
            model_metadata,
        ) = load_model_artifacts()
        if "model_version" not in model_metadata:
            raise ValueError(
                "model metadata must contain model_version"
            )
        expected_model_version = (
            model_metadata["model_version"]
        )
        expected_columns = list(
            model_columns
        )
    else:
        expected_columns = list(
            expected_columns
        )
    (
        reference_df,
        reference_metadata,
    ) = verify_reference_artifact(
        data_path=reference_data_path,
        metadata_path=(
            reference_metadata_path
        ),
        expected_model_version=(
            expected_model_version
        ),
        expected_columns=expected_columns,
    )
    current_df = pd.read_csv(
        current_data_path
    )
    current_df.columns = [
        int(column)
        if str(column).lstrip("-").isdigit()
        else column
        for column in current_df.columns
    ]
    if current_df.empty:
        raise ValueError(
            "current data must not be empty"
        )
    actual_current_columns = (
        current_df.columns.tolist()
    )
    if actual_current_columns != expected_columns:
        raise ValueError(
            "current feature schema or order "
            "does not match model columns"
        )
    start_time = perf_counter()
    drift_report_df = generate_drift_report(
        reference_df=reference_df,
        current_df=current_df,
        features=expected_columns,
        bins=reference_metadata["psi_bins"],
        epsilon=reference_metadata["epsilon"],
        warning_threshold=(
            reference_metadata[
                "warning_threshold"
            ]
        ),
        high_threshold=(
            reference_metadata[
                "high_threshold"
            ]
        ),
    )
    runtime_seconds = float(
        perf_counter() - start_time
    )
    report_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    drift_report_df.to_csv(
        report_output_path,
        index=False,
    )
    summary = {
        "reference_name": (
            reference_metadata[
                "reference_name"
            ]
        ),
        "reference_version": (
            reference_metadata[
                "reference_version"
            ]
        ),
        "model_version": (
            expected_model_version
        ),
        "reference_samples": int(
            len(reference_df)
        ),
        "current_samples": int(
            len(current_df)
        ),
        "evaluated_features": int(
            len(drift_report_df)
        ),
        "low_drift_features": int(
            drift_report_df[
                "drift_level"
            ].eq("low").sum()
        ),
        "warning_drift_features": int(
            drift_report_df[
                "drift_level"
            ].eq("warning").sum()
        ),
        "high_drift_features": int(
            drift_report_df[
                "drift_level"
            ].eq("high").sum()
        ),
        "large_missing_shift_features": int(
            drift_report_df[
                "large_missing_shift"
            ].sum()
        ),
        "requires_investigation_features": int(
            drift_report_df[
                "requires_investigation"
            ].sum()
        ),
        "median_psi": float(
            drift_report_df["psi"].median()
        ),
        "maximum_psi": float(
            drift_report_df["psi"].max()
        ),
        "runtime_seconds": runtime_seconds,
        "status": "success",
        "requires_investigation": bool(
            drift_report_df[
                "requires_investigation"
            ].any()
        ),
    }
    summary_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with open(
        summary_output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )
    return {
        **summary,
        "report_output_path": str(
            report_output_path.resolve()
        ),
        "summary_output_path": str(
            summary_output_path.resolve()
        ),
    }

def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Run PSI-based drift analysis using "
            "a verified reference artifact."
        )
    )
    parser.add_argument(
        "--reference-data",
        required=True,
        help="Path to the reference CSV artifact.",
    )
    parser.add_argument(
        "--reference-metadata",
        required=True,
        help="Path to the reference metadata JSON.",
    )
    parser.add_argument(
        "--current-data",
        required=True,
        help="Path to the current-window CSV.",
    )
    parser.add_argument(
        "--report-output",
        required=True,
        help="Path for the feature-level drift report CSV.",
    )
    parser.add_argument(
        "--summary-output",
        required=True,
        help="Path for the drift summary JSON.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    arguments = parse_arguments()
    result = run_drift_analysis(
        reference_data_path=(
            arguments.reference_data
        ),
        reference_metadata_path=(
            arguments.reference_metadata
        ),
        current_data_path=(
            arguments.current_data
        ),
        report_output_path=(
            arguments.report_output
        ),
        summary_output_path=(
            arguments.summary_output
        ),
    )
    print(
        "Reference:",
        (
            f"{result['reference_name']} "
            f"{result['reference_version']}"
        ),
    )
    print(
        "Model version:",
        result["model_version"],
    )
    print(
        "Reference samples:",
        result["reference_samples"],
    )
    print(
        "Current samples:",
        result["current_samples"],
    )

    print(
        "Evaluated features:",
        result["evaluated_features"],
    )
    print(
        "Low drift features:",
        result["low_drift_features"],
    )
    print(
        "Warning drift features:",
        result["warning_drift_features"],
    )
    print(
        "High drift features:",
        result["high_drift_features"],
    )
    print(
        "Requires investigation:",
        result["requires_investigation"],
    )
    print(
        "Runtime:",
        f"{result['runtime_seconds']:.4f} seconds",
    )
    print(
        "Report file:",
        result["report_output_path"],
    )
    print(
        "Summary file:",
        result["summary_output_path"],
    )