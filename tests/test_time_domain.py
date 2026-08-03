import numpy as np
import pytest

from src.features.time_domain import (
    calculate_time_domain_features,
)


def test_calculate_time_domain_features_returns_expected_values():
    window = np.array(
        [
            1.0,
            -1.0,
            1.0,
            -1.0,
        ]
    )

    features = calculate_time_domain_features(window)

    assert features["mean"] == pytest.approx(0.0)
    assert features["standard_deviation"] == pytest.approx(1.0)
    assert features["rms"] == pytest.approx(1.0)
    assert features["peak_to_peak"] == pytest.approx(2.0)
    assert features["absolute_peak"] == pytest.approx(1.0)
    assert features["skewness"] == pytest.approx(0.0)
    assert features["kurtosis"] == pytest.approx(1.0)
    assert features["crest_factor"] == pytest.approx(1.0)


def test_calculate_time_domain_features_rejects_non_array():
    with pytest.raises(
        TypeError,
        match="Window must be a NumPy array",
    ):
        calculate_time_domain_features([1.0, 2.0])


def test_calculate_time_domain_features_rejects_two_dimensions():
    window = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    with pytest.raises(
        ValueError,
        match="Expected a one-dimensional window",
    ):
        calculate_time_domain_features(window)


def test_calculate_time_domain_features_rejects_empty_window():
    window = np.array([])

    with pytest.raises(
        ValueError,
        match="Window must not be empty",
    ):
        calculate_time_domain_features(window)


def test_calculate_time_domain_features_rejects_non_numeric_values():
    window = np.array(
        [
            "normal",
            "fault",
        ]
    )

    with pytest.raises(
        TypeError,
        match="Window must contain numeric values",
    ):
        calculate_time_domain_features(window)


def test_calculate_time_domain_features_rejects_non_finite_values():
    window = np.array(
        [
            1.0,
            np.nan,
        ]
    )

    with pytest.raises(
        ValueError,
        match="Window must contain only finite values",
    ):
        calculate_time_domain_features(window)


def test_time_domain_features_rejects_constant_window():
    window = np.ones(4)

    with pytest.raises(
        ValueError,
        match="Window must not be constant",
    ):
        calculate_time_domain_features(window)
