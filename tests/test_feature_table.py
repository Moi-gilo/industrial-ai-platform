import numpy as np
import pandas as pd
import pytest

from src.features.feature_table import (
    build_feature_table,
)


def test_build_feature_table_creates_one_row_per_window():
    sampling_rate = 16.0
    sample_count = 16

    time = np.arange(sample_count) / sampling_rate

    windows = np.vstack(
        [
            np.sin(2.0 * np.pi * 2.0 * time),
            np.sin(2.0 * np.pi * 4.0 * time),
        ]
    )

    metadata = pd.DataFrame(
        {
            "window_id": [
                "window_0000",
                "window_0001",
            ],
            "sampling_rate_hz": [
                sampling_rate,
                sampling_rate,
            ],
        }
    )

    feature_table = build_feature_table(
        windows,
        metadata,
    )

    assert feature_table.shape == (2, 13)

    assert feature_table["window_id"].tolist() == [
        "window_0000",
        "window_0001",
    ]

    assert feature_table["dominant_frequency_hz"].tolist() == pytest.approx(
        [
            2.0,
            4.0,
        ]
    )

    numeric_features = feature_table.drop(columns="window_id").to_numpy()

    assert np.isfinite(numeric_features).all()


def test_build_feature_table_rejects_count_mismatch():
    windows = np.ones(
        (
            2,
            16,
        )
    )

    metadata = pd.DataFrame(
        {
            "window_id": ["window_0000"],
            "sampling_rate_hz": [16.0],
        }
    )

    with pytest.raises(
        ValueError,
        match="Window and metadata counts do not match",
    ):
        build_feature_table(
            windows,
            metadata,
        )


def test_build_feature_table_rejects_duplicate_window_ids():
    windows = np.vstack(
        [
            np.arange(16, dtype=np.float64),
            np.arange(16, dtype=np.float64),
        ]
    )

    metadata = pd.DataFrame(
        {
            "window_id": [
                "window_0000",
                "window_0000",
            ],
            "sampling_rate_hz": [
                16.0,
                16.0,
            ],
        }
    )

    with pytest.raises(
        ValueError,
        match="duplicate window IDs",
    ):
        build_feature_table(
            windows,
            metadata,
        )
