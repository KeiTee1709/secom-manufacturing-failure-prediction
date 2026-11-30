import numpy as np
import pandas as pd
from numbers import Integral, Real

def classify_drift_level(
    psi,
    warning_threshold=0.10,
    high_threshold=0.25,
):
    numeric_values = {
        "psi": psi,
        "warning_threshold": warning_threshold,
        "high_threshold": high_threshold,
    }
    for name, value in numeric_values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
        ):
            raise TypeError(
                f"{name} must be a number"
            )
    if psi < 0:
        raise ValueError(
            "psi must not be negative"
        )
    if warning_threshold < 0:
        raise ValueError(
            "warning_threshold must not be negative"
        )
    if high_threshold <= warning_threshold:
        raise ValueError(
            "high_threshold must be greater than "
            "warning_threshold"
        )
    if psi < warning_threshold:
        return "low"
    if psi <= high_threshold:
        return "warning"
    return "high"

def calculate_feature_psi(
    reference_series,
    current_series,
    bins=10,
    epsilon=1e-6,
):
    if not isinstance(
        reference_series,
        pd.Series,
    ):
        raise TypeError(
            "reference_series must be a pandas Series"
        )
    if not isinstance(
        current_series,
        pd.Series,
    ):
        raise TypeError(
            "current_series must be a pandas Series"
        )
    if reference_series.empty:
        raise ValueError(
            "reference_series must not be empty"
        )
    if current_series.empty:
        raise ValueError(
            "current_series must not be empty"
        )
    if (
        isinstance(bins, bool)
        or not isinstance(bins, Integral)
    ):
        raise TypeError(
            "bins must be an integer"
        )
    if bins < 2:
        raise ValueError(
            "bins must be at least 2"
        )
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, Real)
    ):
        raise TypeError(
            "epsilon must be a number"
        )
    if not 0 < epsilon < 1:
        raise ValueError(
            "epsilon must be between 0 and 1"
        )
    if not pd.api.types.is_numeric_dtype(
        reference_series
    ):
        raise TypeError(
            "reference_series must contain numeric data"
        )
    if not pd.api.types.is_numeric_dtype(
        current_series
    ):
        raise TypeError(
            "current_series must contain numeric data"
        )
    reference_non_missing = (
        reference_series.dropna()
    )
    current_non_missing = (
        current_series.dropna()
    )
    if reference_non_missing.empty:
        raise ValueError(
            "reference_series must contain "
            "at least one non-missing value"
        )
    if current_non_missing.empty:
        raise ValueError(
            "current_series must contain "
            "at least one non-missing value"
        )
    if not np.isfinite(
        reference_non_missing.to_numpy()
    ).all():
        raise ValueError(
            "reference_series must contain only finite values"
        )
    if not np.isfinite(
        current_non_missing.to_numpy()
    ).all():
        raise ValueError(
            "current_series must contain only finite values"
        )
    reference_missing_rate = float(
        reference_series.isna().mean()
    )
    current_missing_rate = float(
        current_series.isna().mean()
    )
    missing_rate_difference = float(
        current_missing_rate
        - reference_missing_rate
    )
    if reference_non_missing.nunique() == 1:
        constant_value = float(
            reference_non_missing.iloc[0]
        )
        bin_edges = np.array([
            -np.inf,
            constant_value,
            np.inf,
        ])
    else:
        _, bin_edges = pd.qcut(
            reference_non_missing,
            q=bins,
            retbins=True,
            duplicates="drop",
        )
        bin_edges = np.asarray(
            bin_edges,
            dtype=float,
        )
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
    if len(bin_edges) < 2:
        raise ValueError(
            "unable to create valid bins "
            "from reference_series"
        )
    bin_count = len(bin_edges) - 1
    reference_binned = pd.cut(
        reference_non_missing,
        bins=bin_edges,
        include_lowest=True,
    )
    current_binned = pd.cut(
        current_non_missing,
        bins=bin_edges,
        include_lowest=True,
    )
    categories = (
        reference_binned.cat.categories
    )
    reference_proportions = (
        reference_binned
        .value_counts(
            normalize=True,
            sort=False,
        )
        .reindex(
            categories,
            fill_value=0.0,
        )
        .to_numpy(dtype=float)
    )
    current_proportions = (
        current_binned
        .value_counts(
            normalize=True,
            sort=False,
        )
        .reindex(
            categories,
            fill_value=0.0,
        )
        .to_numpy(dtype=float)
    )
    reference_safe = np.clip(
        reference_proportions,
        epsilon,
        None,
    )
    current_safe = np.clip(
        current_proportions,
        epsilon,
        None,
    )
    psi_by_bin = (
        current_safe
        - reference_safe
    ) * np.log(
        current_safe
        / reference_safe
    )
    psi = float(
        psi_by_bin.sum()
    )
    return {
        "psi": psi,
        "reference_missing_rate": (
            reference_missing_rate
        ),
        "current_missing_rate": (
            current_missing_rate
        ),
        "missing_rate_difference": (
            missing_rate_difference
        ),
        "bin_count": int(
            bin_count
        ),
    }

def generate_drift_report(
    reference_df,
    current_df,
    features=None,
    bins=10,
    epsilon=1e-6,
    warning_threshold=0.10,
    high_threshold=0.25,
):
    if not isinstance(
        reference_df,
        pd.DataFrame,
    ):
        raise TypeError(
            "reference_df must be a pandas DataFrame"
        )
    if not isinstance(
        current_df,
        pd.DataFrame,
    ):
        raise TypeError(
            "current_df must be a pandas DataFrame"
        )
    if reference_df.empty:
        raise ValueError(
            "reference_df must not be empty"
        )
    if current_df.empty:
        raise ValueError(
            "current_df must not be empty"
        )
    if features is None:
        features = reference_df.columns.tolist()
    else:
        features = list(features)
    if not features:
        raise ValueError(
            "features must not be empty"
        )
    missing_reference_features = [
        feature
        for feature in features
        if feature not in reference_df.columns
    ]
    if missing_reference_features:
        raise ValueError(
            "reference_df is missing features: "
            f"{missing_reference_features}"
        )
    missing_current_features = [
        feature
        for feature in features
        if feature not in current_df.columns
    ]
    if missing_current_features:
        raise ValueError(
            "current_df is missing features: "
            f"{missing_current_features}"
        )
    report_rows = []
    for feature in features:
        psi_result = calculate_feature_psi(
            reference_series=reference_df[feature],
            current_series=current_df[feature],
            bins=bins,
            epsilon=epsilon,
        )
        drift_level = classify_drift_level(
            psi=psi_result["psi"],
            warning_threshold=warning_threshold,
            high_threshold=high_threshold,
        )
        reference_non_missing = (
            reference_df[feature]
            .dropna()
        )
        current_non_missing = (
            current_df[feature]
            .dropna()
        )
        reference_unique_count = int(
            reference_non_missing.nunique()
        )
        current_unique_count = int(
            current_non_missing.nunique()
        )
        reference_unique_rate = float(
            reference_unique_count
            / len(reference_non_missing)
        )
        current_unique_rate = float(
            current_unique_count
            / len(current_non_missing)
        )
        missing_shift = abs(
            psi_result[
                "missing_rate_difference"
            ]
        )
        requires_investigation = bool(
            drift_level == "high"
            or missing_shift >= 0.10
        )
        report_rows.append({
            "feature": feature,
            "psi": psi_result["psi"],
            "reference_missing_rate": (
                psi_result[
                    "reference_missing_rate"
                ]
            ),
            "current_missing_rate": (
                psi_result[
                    "current_missing_rate"
                ]
            ),
            "missing_rate_difference": (
                psi_result[
                    "missing_rate_difference"
                ]
            ),
            "drift_level": drift_level,
            "reference_samples": int(
                len(reference_df)
            ),
            "current_samples": int(
                len(current_df)
            ),
            "bin_count": psi_result["bin_count"],
            "reference_unique_count": (
                reference_unique_count
            ),
            "current_unique_count": (
                current_unique_count
            ),
            "reference_unique_rate": (
                reference_unique_rate
            ),
            "current_unique_rate": (
                current_unique_rate
            ),
            "reference_mean": float(
                reference_non_missing.mean()
            ),
            "current_mean": float(
                current_non_missing.mean()
            ),
            "reference_std": float(
                reference_non_missing.std()
            ),
            "current_std": float(
                current_non_missing.std()
            ),
            "large_missing_shift": bool(
                missing_shift >= 0.10
            ),
            "near_constant_reference": bool(
                reference_unique_count <= 2
            ),
            "requires_investigation": (
                requires_investigation
            ),
        })
    report_df = pd.DataFrame(
        report_rows
    )
    return report_df.sort_values(
        by="psi",
        ascending=False,
    ).reset_index(drop=True)