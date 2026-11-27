import argparse
from pathlib import Path
import pandas as pd
from src.inference import (
    load_model_artifacts,
    predict_batch,
)


def run_batch_inference(
    input_path,
    output_path,
):
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"input file not found: {input_path}"
        )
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
    prediction_df = predict_batch(
        raw_samples_df=raw_samples_df,
        fitted_pipeline=fitted_pipeline,
        kept_columns=kept_columns,
        metadata=metadata,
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
    summary = {
        "input_samples": int(
            len(raw_samples_df)
        ),
        "predicted_failures": int(
            prediction_df[
                "prediction"
            ].sum()
        ),
        "inspection_rate": float(
            prediction_df[
                "prediction"
            ].mean()
        ),
        "output_path": str(
            output_path.resolve()
        ),
    }
    return summary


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
    return parser.parse_args()

if __name__ == "__main__":
    arguments = parse_arguments()
    result = run_batch_inference(
        input_path=arguments.input,
        output_path=arguments.output,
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
        result["output_path"],
    )