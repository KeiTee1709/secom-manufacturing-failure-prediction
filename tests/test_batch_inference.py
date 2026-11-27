import pandas as pd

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

    input_df.to_csv(
        input_path,
        index=False,
    )

    summary = run_batch_inference(
        input_path=input_path,
        output_path=output_path,
    )

    output_df = pd.read_csv(
        output_path
    )

    assert output_path.exists()
    assert summary["input_samples"] == 10
    assert summary["predicted_failures"] == 3
    assert summary["inspection_rate"] == 0.3

    assert output_df.shape == (10, 5)

    assert output_df.columns.tolist() == [
        "source_index",
        "failure_probability",
        "decision_threshold",
        "prediction",
        "prediction_label",
    ]