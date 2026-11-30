import pytest
import numpy as np
import pandas as pd

from src.drift import (
    calculate_feature_psi,
    classify_drift_level,
    generate_drift_report,
)

@pytest.mark.parametrize(
    (
        "psi",
        "expected_level",
    ),
    [
        (0.00, "low"),
        (0.0999, "low"),
        (0.10, "warning"),
        (0.20, "warning"),
        (0.25, "warning"),
        (0.2501, "high"),
        (1.00, "high"),
    ],
)

def test_classify_drift_level_boundaries(
    psi,
    expected_level,
):
    assert (
        classify_drift_level(psi)
        == expected_level
    )

def test_classify_drift_level_rejects_negative_psi():
    with pytest.raises(
        ValueError,
        match="psi must not be negative",
    ):
        classify_drift_level(-0.01)

def test_classify_drift_level_rejects_invalid_threshold_order():
    with pytest.raises(
        ValueError,
        match=(
            "high_threshold must be greater than "
            "warning_threshold"
        ),
    ):
        classify_drift_level(
            psi=0.1,
            warning_threshold=0.25,
            high_threshold=0.10,
        )

def test_calculate_feature_psi_is_zero_for_identical_data():
    reference = pd.Series(
        np.arange(100, dtype=float)
    )
    current = reference.copy()
    result = calculate_feature_psi(
        reference_series=reference,
        current_series=current,
        bins=10,
    )
    assert np.isclose(
        result["psi"],
        0.0,
    )
    assert result[
        "reference_missing_rate"
    ] == 0.0
    assert result[
        "current_missing_rate"
    ] == 0.0
    assert result[
        "missing_rate_difference"
    ] == 0.0
    assert result["bin_count"] == 10

def test_calculate_feature_psi_detects_strong_shift():
    reference = pd.Series(
        np.arange(100, dtype=float)
    )
    current = pd.Series(
        np.arange(
            1000,
            1100,
            dtype=float,
        )
    )
    result = calculate_feature_psi(
        reference_series=reference,
        current_series=current,
        bins=10,
    )
    assert result["psi"] > 0.25
    assert (
        classify_drift_level(
            result["psi"]
        )
        == "high"
    )

def test_calculate_feature_psi_reports_missing_rate_change():
    reference = pd.Series([
        1.0,
        2.0,
        3.0,
        np.nan,
    ])
    current = pd.Series([
        1.0,
        2.0,
        np.nan,
        np.nan,
    ])
    result = calculate_feature_psi(
        reference_series=reference,
        current_series=current,
        bins=2,
    )
    assert np.isclose(
        result["reference_missing_rate"],
        0.25,
    )
    assert np.isclose(
        result["current_missing_rate"],
        0.50,
    )
    assert np.isclose(
        result["missing_rate_difference"],
        0.25,
    )

def test_calculate_feature_psi_handles_current_outside_reference_range():
    reference = pd.Series(
        np.arange(100, dtype=float)
    )
    current = pd.Series([
        -1000.0,
        -500.0,
        1500.0,
        2000.0,
    ])
    result = calculate_feature_psi(
        reference_series=reference,
        current_series=current,
        bins=10,
    )
    assert np.isfinite(result["psi"])
    assert result["psi"] > 0.25

def test_calculate_feature_psi_handles_constant_reference():
    reference = pd.Series([
        5.0,
        5.0,
        5.0,
        5.0,
    ])
    current = pd.Series([
        5.0,
        5.0,
        10.0,
        10.0,
    ])
    result = calculate_feature_psi(
        reference_series=reference,
        current_series=current,
        bins=10,
    )
    assert np.isfinite(result["psi"])
    assert result["bin_count"] == 2
    assert result["psi"] > 0.0

def test_calculate_feature_psi_rejects_all_missing_reference():
    reference = pd.Series([
        np.nan,
        np.nan,
    ])
    current = pd.Series([
        1.0,
        2.0,
    ])
    with pytest.raises(
        ValueError,
        match=(
            "reference_series must contain "
            "at least one non-missing value"
        ),
    ):
        calculate_feature_psi(
            reference_series=reference,
            current_series=current,
        )

def test_calculate_feature_psi_rejects_infinite_values():
    reference = pd.Series([
        1.0,
        2.0,
        np.inf,
    ])
    current = pd.Series([
        1.0,
        2.0,
        3.0,
    ])
    with pytest.raises(
        ValueError,
        match=(
            "reference_series must contain "
            "only finite values"
        ),
    ):
        calculate_feature_psi(
            reference_series=reference,
            current_series=current,
        )

def test_generate_drift_report_sorts_features_by_psi():
    reference_df = pd.DataFrame({
        "stable_feature": np.arange(
            100,
            dtype=float,
        ),
        "shifted_feature": np.arange(
            100,
            dtype=float,
        ),
    })
    current_df = pd.DataFrame({
        "stable_feature": np.arange(
            100,
            dtype=float,
        ),
        "shifted_feature": np.arange(
            1000,
            1100,
            dtype=float,
        ),
    })
    report_df = generate_drift_report(
        reference_df=reference_df,
        current_df=current_df,
        bins=10,
    )
    assert len(report_df) == 2
    assert report_df.iloc[0]["feature"] == (
        "shifted_feature"
    )
    assert report_df.iloc[0]["drift_level"] == "high"
    stable_row = report_df[
        report_df["feature"]
        == "stable_feature"
    ].iloc[0]
    assert np.isclose(
        stable_row["psi"],
        0.0,
    )
    assert stable_row["drift_level"] == "low"
    required_report_columns = {
        "feature",
        "psi",
        "drift_level",
        "reference_missing_rate",
        "current_missing_rate",
        "missing_rate_difference",
        "reference_unique_count",
        "current_unique_count",
        "reference_unique_rate",
        "current_unique_rate",
        "reference_mean",
        "current_mean",
        "reference_std",
        "current_std",
        "large_missing_shift",
        "near_constant_reference",
        "requires_investigation",
    }
    assert required_report_columns.issubset(
        report_df.columns
    )
    shifted_row = report_df[
        report_df["feature"]
        == "shifted_feature"
        ].iloc[0]
    assert bool(
        shifted_row["requires_investigation"]
    ) is True