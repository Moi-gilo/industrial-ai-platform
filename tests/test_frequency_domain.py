import numpy as np
import pytest

from src.features.frequency_domain import (
    calculate_frequency_domain_features,
    calculate_power_spectrum,
)


def test_calculate_power_spectrum_finds_sine_frequency():
    sampling_rate = 16.0
    sample_count = 16
    signal_frequency = 4.0

    time = np.arange(sample_count) / sampling_rate

    window = np.sin(2.0 * np.pi * signal_frequency * time)

    frequencies, power_spectrum = calculate_power_spectrum(
        window,
        sampling_rate,
    )

    dominant_index = np.argmax(power_spectrum[1:]) + 1

    assert frequencies.shape == power_spectrum.shape
    assert frequencies.size == 9
    assert frequencies[dominant_index] == pytest.approx(signal_frequency)


def test_calculate_power_spectrum_rejects_constant_window():
    window = np.ones(16)

    with pytest.raises(
        ValueError,
        match="Window must not be constant",
    ):
        calculate_power_spectrum(
            window,
            sampling_rate=12_000.0,
        )


def test_calculate_power_spectrum_rejects_invalid_sampling_rate():
    window = np.arange(
        16,
        dtype=np.float64,
    )

    with pytest.raises(
        ValueError,
        match="Sampling rate must be greater than zero",
    ):
        calculate_power_spectrum(
            window,
            sampling_rate=0.0,
        )


def test_calculate_frequency_domain_features():
    sampling_rate = 16.0
    sample_count = 16
    signal_frequency = 4.0

    time = np.arange(sample_count) / sampling_rate

    window = 5.0 + np.sin(2.0 * np.pi * signal_frequency * time)

    features = calculate_frequency_domain_features(
        window,
        sampling_rate,
    )

    assert set(features) == {
        "dominant_frequency_hz",
        "spectral_centroid_hz",
        "spectral_bandwidth_hz",
        "spectral_entropy",
    }

    assert features["dominant_frequency_hz"] == pytest.approx(signal_frequency)

    assert features["spectral_centroid_hz"] == pytest.approx(
        signal_frequency,
        abs=0.01,
    )

    assert features["spectral_bandwidth_hz"] > 0.0

    assert 0.0 <= features["spectral_entropy"] <= 1.0
