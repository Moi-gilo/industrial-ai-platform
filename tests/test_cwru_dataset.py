import numpy as np
import pandas as pd
from scipy.io import savemat

from src.datasets.cwru_dataset import build_cwru_window_dataset


def test_build_cwru_window_dataset(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    savemat(
        raw_dir / "105.mat",
        {
            "X105_DE_time": np.arange(
                1.0,
                7.0,
            ).reshape(-1, 1),
            "X105RPM": np.array([[1797]]),
        },
    )

    savemat(
        raw_dir / "118.mat",
        {
            "X118_DE_time": np.arange(
                10.0,
                16.0,
            ).reshape(-1, 1),
            "X118RPM": np.array([[1796]]),
        },
    )

    manifest = pd.DataFrame(
        [
            {
                "file_name": "105.mat",
                "official_name": "IR007_0",
                "label": "inner_race",
                "load_hp": 0,
                "nominal_rpm": 1797,
                "sampling_rate_hz": 12000,
                "fault_size_in": 0.007,
                "outer_race_position": None,
            },
            {
                "file_name": "118.mat",
                "official_name": "B007_0",
                "label": "ball",
                "load_hp": 0,
                "nominal_rpm": 1797,
                "sampling_rate_hz": 12000,
                "fault_size_in": 0.007,
                "outer_race_position": None,
            },
        ]
    )

    manifest_path = tmp_path / "manifest.csv"
    manifest.to_csv(
        manifest_path,
        index=False,
    )

    windows, metadata = build_cwru_window_dataset(
        manifest_path,
        raw_dir,
        window_size=4,
        stride=2,
    )

    assert windows.shape == (4, 4)
    assert len(metadata) == 4

    assert metadata["source_file"].tolist() == [
        "105.mat",
        "105.mat",
        "118.mat",
        "118.mat",
    ]

    assert metadata["start_sample"].tolist() == [
        0,
        2,
        0,
        2,
    ]

    np.testing.assert_array_equal(
        windows[0],
        np.array([1.0, 2.0, 3.0, 4.0]),
    )

    np.testing.assert_array_equal(
        windows[-1],
        np.array([12.0, 13.0, 14.0, 15.0]),
    )
