import argparse
import json
from pathlib import Path
from time import perf_counter
import pandas as pd
from src.inference import (
    load_model_artifacts,
    predict_batch,
)
from src.monitoring import (
    summarize_prediction_batch,
)

def run_batch_inference(
    input_path,
    output_path,
    summary_output_path,
    batch_id,
):
    input_path = Path(input_path)
    output_path = Path(output_path)
    summary_output_path = Path(
        summary_output_path
    )
    if not input_path.exists():
        raise FileNotFoundError(
            f"input file not found: {input_path}"
        )
    start_time = perf_counter()
    raw_samples_df = pd.read_csv(
        input_path
    )
    try:
        raw_samples_df.columns = [
            int(column)
            for column in raw_samples_df.columns
        ]
    except ValueError as error:
        raise ValueError(
            "input CSV feature columns must be integer-compatible"
        ) from error
    (
        fitted_pipeline,
        kept_columns,
        metadata,
    ) = load_model_artifacts()
    if "model_version" not in metadata:
        raise ValueError(
            "metadata must contain model_version"
        )
    model_version = metadata[
        "model_version"
    ]
    prediction_df = predict_batch(
        raw_samples_df=raw_samples_df,
        fitted_pipeline=fitted_pipeline,
        kept_columns=kept_columns,
        metadata=metadata,
    )
    runtime_seconds = (
            perf_counter() - start_time
    )
    monitoring_summary = (
        summarize_prediction_batch(
            prediction_df=prediction_df,
            runtime_seconds=runtime_seconds,
            model_version=model_version,
            batch_id=batch_id,
        )
    )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    prediction_df.to_csv(
        output_path,
        index=True,
        index_label="source_index",
    )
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
            monitoring_summary,
            file,
            indent=2,
        )
    result = {
        **monitoring_summary,
        "prediction_output_path": str(
            output_path.resolve()
        ),
        "summary_output_path": str(
            summary_output_path.resolve()
        ),
    }
    return result

def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Run SECOM batch failure inference "
            "from a raw measurement CSV."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV containing raw features.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path for prediction output CSV.",
    )
    parser.add_argument(
        "--summary-output",
        required=True,
        help="Path for batch monitoring summary JSON.",
    )
    parser.add_argument(
        "--batch-id",
        required=True,
        help="Unique identifier for the inference batch.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    arguments = parse_arguments()
    result = run_batch_inference(
        input_path=arguments.input,
        output_path=arguments.output,
        summary_output_path=(
            arguments.summary_output
        ),
        batch_id=arguments.batch_id,
    )
    print(
        "Input samples:",
        result["input_samples"],
    )
    print(
        "Predicted failures:",
        result["predicted_failures"],
    )
    print(
        "Inspection rate:",
        f"{result['inspection_rate']:.2%}",
    )
    print(
        "Output file:",
        result["prediction_output_path"],
    )
    print(
        "Batch ID:",
        result["batch_id"],
    )
    print(
        "Model version:",
        result["model_version"],
    )
    print(
        "Mean failure probability:",
        f"{result['mean_failure_probability']:.4f}",
    )
    print(
        "P95 failure probability:",
        f"{result['p95_failure_probability']:.4f}",
    )
    print(
        "Runtime:",
        f"{result['runtime_seconds']:.4f} seconds",
    )
    print(
        "Summary file:",
        result["summary_output_path"],
    )