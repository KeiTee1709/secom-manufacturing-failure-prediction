import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def identify_high_missing_columns(
    X_train,
    threshold = 0.80,
):
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    missing_ratio = X_train.isna().mean()
    high_missing_columns = (
        missing_ratio[missing_ratio > threshold]
        .index
        .tolist()
    )
    return high_missing_columns

def drop_selected_columns(
    X,
    columns_to_drop,
):
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    columns_to_drop = list(columns_to_drop)
    missing_columns = [i for i in columns_to_drop if i not in X.columns]
    if missing_columns:
        raise ValueError(
            "columns_to_drop contains columns "
            f"not found in X: {missing_columns}"
        )
    X_reduced = X.drop(columns=columns_to_drop)
    return X_reduced

def build_logistic_pipeline():
    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
            ),
        ),
        (
            "variance",
            VarianceThreshold(
                threshold=0.001,
            ),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "model",
            LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

if __name__ == "__main__":
    from src.data_loader import (
        load_raw_secom_dataset,
    )
    from src.data_split import (
        create_time_ordered_split,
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
    high_missing_columns = (
        identify_high_missing_columns(
            X_train_raw,
            threshold=0.80,
        )
    )
    X_train_reduced = drop_selected_columns(
        X_train_raw,
        high_missing_columns,
    )
    X_valid_reduced = drop_selected_columns(
        X_valid_raw,
        high_missing_columns,
    )
    X_holdout_reduced = drop_selected_columns(
        X_holdout_raw,
        high_missing_columns,
    )
    pipeline = build_logistic_pipeline()
    pipeline.fit(
        X_train_reduced,
        y_train,
    )
    selected_feature_count = (
        pipeline
        .named_steps["variance"]
        .get_support()
        .sum()
    )
    print(
        "High-missing columns removed:",
        len(high_missing_columns),
    )
    print(
        "Reduced shapes:",
        X_train_reduced.shape,
        X_valid_reduced.shape,
        X_holdout_reduced.shape,
    )
    print(
        "Selected feature count:",
        selected_feature_count,
    )