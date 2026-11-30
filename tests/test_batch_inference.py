import pandas as pd
import json
from src.batch_inference import (
    run_batch_inference,
)
from src.data_loader import (
    load_secom_measurements,
)

def test_run_batch_inference_writes_output_csv(
    tmp_path,
):
    input_df = (
        load_secom_measurements()
        .iloc[:10]
        .copy()
    )
    input_path = (
        tmp_path / "input.csv"
    )
    output_path = (
        tmp_path / "predictions.csv"
    )
    summary_output_path = (
        tmp_path / "batch_summary.json"
    )
    input_df.to_csv(
        input_path,
        index=False,
    )
    result = run_batch_inference(
        input_path=input_path,
        output_path=output_path,
        summary_output_path=summary_output_path,
        batch_id="test_batch_001",
    )
    output_df = pd.read_csv(
        output_path
    )
    with open(
        summary_output_path,
        "r",
        encoding="utf-8",
    ) as file:
        summary_json = json.load(file)
    assert summary_json["batch_id"] == "test_batch_001"
    assert summary_json["model_version"] == "v1"
    assert summary_json["input_samples"] == 10
    assert summary_json["predicted_failures"] == 3
    assert summary_json["inspection_rate"] == 0.3
    assert summary_json["status"] == "success"
    assert output_path.exists()
    assert summary_output_path.exists()
    assert result["batch_id"] == "test_batch_001"
    assert result["model_version"] == "v1"
    assert result["input_samples"] == 10
    assert result["predicted_failures"] == 3
    assert result["inspection_rate"] == 0.3
    assert (
            0.0
            <= result["mean_failure_probability"]
            <= 1.0
    )
    assert (
            0.0
            <= result["p95_failure_probability"]
            <= 1.0
    )
    assert result["runtime_seconds"] >= 0.0
    assert result["status"] == "success"
    assert (
            result["prediction_output_path"]
            == str(output_path.resolve())
    )
    assert (
            result["summary_output_path"]
            == str(summary_output_path.resolve())
    )
    assert output_df.shape == (10, 5)
    assert output_df.columns.tolist() == [
        "source_index",
        "failure_probability",
        "decision_threshold",
        "prediction",
        "prediction_label",
    ]