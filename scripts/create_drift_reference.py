import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    MODEL_COLUMNS_PATH,
)
from src.data_loader import (
    load_raw_secom_dataset,
)
from src.data_split import (
    create_time_ordered_split,
)
from src.inference import (
    load_model_artifacts,
)
from src.reference_artifact import (
    create_reference_artifact,
)


def main():
    print("Starting drift-reference creation...")

    measurements_df, labels_df = (
        load_raw_secom_dataset()
    )

    (
        X_train_raw,
        X_valid_raw,
        X_holdout_raw,
        _,
        _,
        _,
    ) = create_time_ordered_split(
        measurements_df,
        labels_df,
    )

    X_development_raw = pd.concat(
        [
            X_train_raw,
            X_valid_raw,
        ],
        axis=0,
    ).reset_index(drop=True)

    (
        _,
        kept_columns,
        model_metadata,
    ) = load_model_artifacts()

    X_reference = (
        X_development_raw
        .loc[:, kept_columns]
        .copy()
    )

    X_current = (
        X_holdout_raw
        .loc[:, kept_columns]
        .copy()
    )

    if X_reference.shape != (1253, 582):
        raise ValueError(
            "unexpected reference shape: "
            f"{X_reference.shape}"
        )

    if X_current.shape != (314, 582):
        raise ValueError(
            "unexpected current shape: "
            f"{X_current.shape}"
        )

    artifact_result = create_reference_artifact(
        reference_df=X_reference,
        output_directory=(
            ARTIFACTS_DIR / "drift"
        ),
        reference_name="secom_reference",
        reference_version="v1",
        model_version=(
            model_metadata["model_version"]
        ),
        source_window=(
            "development_80_percent"
        ),
        feature_schema_file=(
            MODEL_COLUMNS_PATH.name
        ),
        psi_bins=10,
        epsilon=1e-6,
        warning_threshold=0.10,
        high_threshold=0.25,
    )

    sample_directory = DATA_DIR / "sample"

    sample_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    current_path = (
        sample_directory
        / "secom_holdout_314.csv"
    )

    X_current.to_csv(
        current_path,
        index=False,
    )

    print("Reference shape:", X_reference.shape)
    print("Current shape:", X_current.shape)
    print(
        "Reference data:",
        artifact_result["data_path"],
    )
    print(
        "Reference metadata:",
        artifact_result["metadata_path"],
    )
    print(
        "Current data:",
        current_path.resolve(),
    )
    print(
        "SHA-256:",
        artifact_result["data_sha256"],
    )


if __name__ == "__main__":
    main()
