import pandas as pd

from src.data_split import (
    create_time_ordered_split,
)

def test_create_time_ordered_split_preserves_alignment():
    measurements_df = pd.DataFrame({
        "measurement": [
            50.0,
            10.0,
            40.0,
            20.0,
            30.0,
        ],
    })
    labels_df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-05",
            "2026-01-01",
            "2026-01-04",
            "2026-01-02",
            "2026-01-03",
        ]),
        "target": [
            5,
            1,
            4,
            2,
            3,
        ],
    })
    (
        X_train,
        X_valid,
        X_holdout,
        y_train,
        y_valid,
        y_holdout,
    ) = create_time_ordered_split(
        measurements_df,
        labels_df,
        train_ratio=0.60,
        validation_ratio=0.20,
    )
    assert X_train["measurement"].tolist() == [
        10.0,
        20.0,
        30.0,
    ]
    assert y_train.tolist() == [
        1,
        2,
        3,
    ]
    assert X_valid["measurement"].tolist() == [
        40.0,
    ]
    assert y_valid.tolist() == [
        4,
    ]
    assert X_holdout["measurement"].tolist() == [
        50.0,
    ]
    assert y_holdout.tolist() == [
        5,
    ]