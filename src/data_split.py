import pandas as pd

def create_time_ordered_split(
    measurements_df,
    labels_df,
    train_ratio=0.60,
    validation_ratio=0.20,
):
    if not isinstance(
        measurements_df,
        pd.DataFrame,
    ):
        raise TypeError(
            "measurements_df must be a pandas DataFrame"
        )
    if not isinstance(
        labels_df,
        pd.DataFrame,
    ):
        raise TypeError(
            "labels_df must be a pandas DataFrame"
        )
    if len(measurements_df) != len(labels_df):
        raise ValueError(
            "measurements and labels must have the same number of rows"
        )
    if "timestamp" not in labels_df.columns:
        raise ValueError("labels_df must contain timestamp column")
    if "target" not in labels_df.columns:
        raise ValueError("labels_df must contain target column")
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio plus validation_ratio must be less than 1")
    audit_df = pd.DataFrame({
        "timestamp": labels_df["timestamp"],
        "target": labels_df["target"],
        "original_index": range(
            len(labels_df)
        ),
    })
    audit_df = (
        audit_df
        .sort_values(
            "timestamp",
            kind="stable",
        )
        .reset_index(drop=True)
    )
    X_ordered = (
        measurements_df
        .iloc[
            audit_df["original_index"]
        ]
        .reset_index(drop=True)
    )
    y_ordered = (
        audit_df["target"]
        .reset_index(drop=True)
    )
    n_samples = len(X_ordered)
    train_end = int(
        n_samples * train_ratio
    )
    validation_end = int(
        n_samples
        * (
                train_ratio
                + validation_ratio
        )
    )
    X_train_raw = (
        X_ordered
        .iloc[:train_end]
        .reset_index(drop=True)
    )
    X_valid_raw = (
        X_ordered
        .iloc[
            train_end:validation_end
        ]
        .reset_index(drop=True)
    )
    X_holdout_raw = (
        X_ordered
        .iloc[validation_end:]
        .reset_index(drop=True)
    )
    y_train = (
        y_ordered
        .iloc[:train_end]
        .reset_index(drop=True)
    )
    y_valid = (
        y_ordered
        .iloc[
            train_end:validation_end
        ]
        .reset_index(drop=True)
    )
    y_holdout = (
        y_ordered
        .iloc[validation_end:]
        .reset_index(drop=True)
    )
    if "target" not in labels_df.columns:
        raise ValueError(
            "labels_df must contain target column"
        )
    if labels_df["timestamp"].isna().any():
        raise ValueError(
            "timestamp column must not contain missing values"
        )
    return (
        X_train_raw,
        X_valid_raw,
        X_holdout_raw,
        y_train,
        y_valid,
        y_holdout,
    )

if __name__ == "__main__":
    from src.data_loader import (
        load_raw_secom_dataset,
    )

    measurements_df, labels_df = (
        load_raw_secom_dataset()
    )

    (
        X_train_raw,
        X_valid_raw,
        X_holdout_raw,
        y_train,
        y_valid,
        y_holdout,
    ) = create_time_ordered_split(
        measurements_df,
        labels_df,
    )

    print("Train:", X_train_raw.shape)
    print(y_train.value_counts())

    print(
        "\nValidation:",
        X_valid_raw.shape,
    )
    print(y_valid.value_counts())

    print(
        "\nHoldout:",
        X_holdout_raw.shape,
    )
    print(y_holdout.value_counts())