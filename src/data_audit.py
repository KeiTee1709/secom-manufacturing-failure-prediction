from data_loader import (
    load_secom_measurements,
    load_secom_labels,
)

def generate_data_audit_report():
    secom_df = load_secom_measurements(
        r"D:\AI_Learning\secom_project\data\secom.data"
    )
    labels_df = load_secom_labels(
        r"D:\AI_Learning\secom_project\data\secom_labels.data"
    )
    print("=" * 50)
    print("SECOM DATA AUDIT")
    print("=" * 50)
    print(f"Samples: {secom_df.shape[0]}")
    print(f"Features: {secom_df.shape[1]}")
    print(
        f"Total Missing Values: "
        f"{secom_df.isna().sum().sum()}"
    )
    missing_ratio = secom_df.isna().mean()
    feature_gt_50 = (
            missing_ratio > 0.5
    ).sum()
    feature_gt_80 = (
            missing_ratio > 0.8
    ).sum()
    feature_100 = (
            missing_ratio == 1.0
    ).sum()
    print(
        f"Features >50% missing: "
        f"{feature_gt_50}"
    )
    print(
        f"Features >80% missing: "
        f"{feature_gt_80}"
    )
    print(
        f"Features 100% missing: "
        f"{feature_100}"
    )
    print(
        "\nTarget Distribution:"
    )
    print(
        labels_df[0].value_counts()
    )
    top_missing = (
        missing_ratio
        .sort_values(
            ascending=False
        )
        .head(20)
    )
    print("\nTop 20 Missing Features")
    print(top_missing)
    row_missing_ratio = secom_df.isna().mean(axis=1)
    print(
        f"Rows >50% missing: "
        f"{(row_missing_ratio > 0.5).sum()}"
    )
    print(
        f"Rows >80% missing: "
        f"{(row_missing_ratio > 0.8).sum()}"
    )

if __name__ == "__main__":
    generate_data_audit_report()