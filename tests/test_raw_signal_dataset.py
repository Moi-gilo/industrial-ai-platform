import numpy as np
import pandas as pd
import pytest

from src.models.raw_signal_dataset import prepare_raw_signal_splits


def _metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "window_id": [f"window_{index}" for index in range(6)],
            "label": ["normal", "fault"] * 3,
            "split": ["train", "train", "validation", "validation", "test", "test"],
        }
    )


def test_prepare_raw_signal_splits_preserves_alignment():
    windows = np.arange(24, dtype=np.float64).reshape(6, 4)

    splits = prepare_raw_signal_splits(windows, _metadata())

    X_validation, y_validation = splits["validation"]

    np.testing.assert_array_equal(X_validation, windows[2:4])
    assert y_validation.tolist() == ["normal", "fault"]
    assert X_validation.dtype == np.float64


def test_prepare_raw_signal_splits_rejects_non_finite_values():
    windows = np.arange(24, dtype=np.float64).reshape(6, 4)
    windows[0, 0] = np.nan

    with pytest.raises(ValueError, match="missing or infinite"):
        prepare_raw_signal_splits(windows, _metadata())


def test_prepare_raw_signal_splits_rejects_missing_split():
    metadata = _metadata()
    metadata.loc[metadata["split"].eq("test"), "split"] = "validation"

    with pytest.raises(ValueError, match="Expected splits"):
        prepare_raw_signal_splits(np.ones((6, 4)), metadata)
