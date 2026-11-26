import pandas as pd
from src.config import (
    SECOM_DATA_PATH,
    SECOM_LABELS_PATH,
)

def load_secom_measurements(
    file_path=SECOM_DATA_PATH,
):
    measurements_df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        na_values=["NaN"],
    )
    return measurements_df

def load_secom_labels(
    file_path=SECOM_LABELS_PATH,
):
    labels_df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
    )
    labels_df.columns = [
        "label",
        "timestamp",
    ]
    labels_df["timestamp"] = pd.to_datetime(
        labels_df["timestamp"],
        dayfirst=True,
        errors="raise",
    )
    labels_df["target"] = labels_df["label"].replace(
        {
            -1: 0,
            1: 1,
        }
    )
    return labels_df

def load_raw_secom_dataset():
    measurements_df = load_secom_measurements()
    labels_df = load_secom_labels()
    if len(measurements_df) != len(labels_df):
        raise ValueError(
            "measurements and labels must have the same number of rows"
        )
    return measurements_df, labels_df

if __name__ == "__main__":
    measurements_df, labels_df = load_raw_secom_dataset()
    print(
        "Measurements shape:",
        measurements_df.shape,
    )
    print(
        "Labels shape:",
        labels_df.shape,
    )
    print(
        "Target distribution:"
    )
    print(
        labels_df["target"].value_counts()
    )