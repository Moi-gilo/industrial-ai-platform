import numpy as np
import pytest

from src.preprocessing.signal_quality import signal_quality_summary


def test_signal_quality_accepts_clean_signal():
    signal = np.array([1.0, 2.0, 3.0])

    summary = signal_quality_summary(signal)

    assert summary["sample_count"] == 3
    assert summary["nan_count"] == 0
    assert summary["inf_count"] == 0
    assert summary["finite_ratio"] == 1.0
    assert summary["is_constant"] is False
    assert summary["is_valid"] is True


def test_signal_quality_reports_invalid_values():
    signal = np.array(
        [
            1.0,
            2.0,
            np.nan,
            np.inf,
        ]
    )

    summary = signal_quality_summary(signal)

    assert summary["nan_count"] == 1
    assert summary["inf_count"] == 1
    assert summary["finite_count"] == 2
    assert summary["finite_ratio"] == pytest.approx(0.5)
    assert summary["is_valid"] is False


def test_signal_quality_rejects_constant_signal():
    signal = np.array([5.0, 5.0, 5.0])

    summary = signal_quality_summary(signal)

    assert summary["is_constant"] is True
    assert summary["std_value"] == 0.0
    assert summary["is_valid"] is False
