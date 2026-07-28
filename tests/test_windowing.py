import numpy as np
import pytest

from src.preprocessing.windowing import window_signal


def test_window_signal_creates_expected_windows():
    signal = np.arange(10)

    windows, start_indices = window_signal(
        signal,
        window_size=4,
        stride=3,
    )

    expected_windows = np.array(
        [
            [0, 1, 2, 3],
            [3, 4, 5, 6],
            [6, 7, 8, 9],
        ]
    )

    expected_start_indices = np.array(
        [
            0,
            3,
            6,
        ]
    )

    np.testing.assert_array_equal(
        windows,
        expected_windows,
    )

    np.testing.assert_array_equal(
        start_indices,
        expected_start_indices,
    )


def test_window_signal_rejects_short_signal():
    signal = np.arange(3)

    with pytest.raises(
        ValueError,
        match="smaller than",
    ):
        window_signal(
            signal,
            window_size=4,
            stride=1,
        )
