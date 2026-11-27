import numpy as np
import pandas as pd

from src.preprocessing import (
    identify_high_missing_columns,
    drop_selected_columns,
)

def test_high_missing_columns_are_learned_and_applied_consistently():
    X_train = pd.DataFrame({
        "feature_keep": [
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
        ],
        "feature_drop": [
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            10.0,
        ],
        "feature_boundary": [
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            20.0,
        ],
    })
    X_valid = pd.DataFrame({
        "feature_keep": [
            6.0,
            7.0,
        ],
        "feature_drop": [
            11.0,
            12.0,
        ],
        "feature_boundary": [
            21.0,
            22.0,
        ],
    })
    columns_to_drop = (
        identify_high_missing_columns(
            X_train,
            threshold=0.79,
        )
    )
    X_train_reduced = drop_selected_columns(
        X_train,
        columns_to_drop,
    )
    X_valid_reduced = drop_selected_columns(
        X_valid,
        columns_to_drop,
    )
    assert columns_to_drop == [
        "feature_drop",
        "feature_boundary",
    ]
    assert X_train_reduced.columns.tolist() == [
        "feature_keep",
    ]
    assert X_valid_reduced.columns.tolist() == [
        "feature_keep",
    ]
    assert X_train.columns.tolist() == [
        "feature_keep",
        "feature_drop",
        "feature_boundary",
    ]

def test_high_missing_threshold_uses_strictly_greater_than():
    X_train = pd.DataFrame({
        "exact_boundary": [
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            1.0,
        ],
    })
    columns_to_drop = (
        identify_high_missing_columns(
            X_train,
            threshold=0.80,
        )
    )
    assert columns_to_drop == []