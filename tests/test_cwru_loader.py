import numpy as np
import pytest
from scipy.io import savemat

from src.loaders.cwru import load_cwru_file


def test_load_cwru_file_reads_signal_and_rpm(tmp_path):
    mat_path = tmp_path / "105.mat"
    expected_signal = np.array([0.1, 0.2, 0.3])

    savemat(
        mat_path,
        {
            "X105_DE_time": expected_signal.reshape(-1, 1),
            "X105RPM": np.array([[1797]]),
        },
    )

    record = load_cwru_file(mat_path)

    np.testing.assert_array_equal(
        record["signal"],
        expected_signal,
    )

    assert record["rpm"] == 1797
    assert record["source_file"] == "105.mat"


def test_load_cwru_file_allows_missing_rpm(tmp_path):
    mat_path = tmp_path / "98.mat"

    savemat(
        mat_path,
        {
            "X098_DE_time": np.array(
                [
                    [1.0],
                    [2.0],
                    [3.0],
                ]
            ),
        },
    )

    record = load_cwru_file(mat_path)

    assert record["rpm"] is None


def test_load_cwru_file_rejects_missing_drive_end_signal(
    tmp_path,
):
    mat_path = tmp_path / "105.mat"

    savemat(
        mat_path,
        {
            "X105_FE_time": np.array(
                [
                    [1.0],
                    [2.0],
                ]
            ),
        },
    )

    with pytest.raises(
        ValueError,
        match="signal not found",
    ):
        load_cwru_file(mat_path)
