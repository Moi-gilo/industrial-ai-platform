from numbers import Real

import numpy as np


def calculate_power_spectrum(
    window: np.ndarray,
    sampling_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the one-sided power spectrum of one signal window.
    """
    if not isinstance(window, np.ndarray):
        raise TypeError("Window must be a NumPy array")

    if window.ndim != 1:
        raise ValueError(f"Expected a one-dimensional window, got: {window.shape}")

    if window.size < 4:
        raise ValueError("Window must contain at least four samples")

    if not np.issubdtype(window.dtype, np.number):
        raise TypeError("Window must contain numeric values")

    if np.iscomplexobj(window):
        raise TypeError("Window must contain real values")

    if not np.isfinite(window).all():
        raise ValueError("Window must contain only finite values")

    if isinstance(sampling_rate, bool) or not isinstance(sampling_rate, Real):
        raise TypeError("Sampling rate must be a real number")

    if not np.isfinite(sampling_rate):
        raise ValueError("Sampling rate must be finite")

    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be greater than zero")

    numeric_window = window.astype(
        np.float64,
        copy=False,
    )

    if np.ptp(numeric_window) == 0.0:
        raise ValueError("Window must not be constant")

    centered_window = numeric_window - np.mean(numeric_window)

    hann_window = np.hanning(numeric_window.size)

    windowed_signal = centered_window * hann_window

    fft_values = np.fft.rfft(windowed_signal)

    frequencies = np.fft.rfftfreq(
        numeric_window.size,
        d=1.0 / float(sampling_rate),
    )

    power_spectrum = np.square(np.abs(fft_values))

    return frequencies, power_spectrum


def calculate_frequency_domain_features(
    window: np.ndarray,
    sampling_rate: float,
) -> dict[str, float]:
    """
    Calculate frequency-domain features for one signal window.
    """
    frequencies, power_spectrum = calculate_power_spectrum(
        window,
        sampling_rate,
    )

    analysis_frequencies = frequencies[1:]
    analysis_power = power_spectrum[1:]

    total_power = float(np.sum(analysis_power))

    if total_power <= 0.0:
        raise ValueError("Power spectrum must contain positive power")

    dominant_index = int(np.argmax(analysis_power))

    dominant_frequency = float(analysis_frequencies[dominant_index])

    spectral_centroid = float(
        np.sum(analysis_frequencies * analysis_power) / total_power
    )

    spectral_bandwidth = float(
        np.sqrt(
            np.sum(np.square(analysis_frequencies - spectral_centroid) * analysis_power)
            / total_power
        )
    )

    power_probabilities = analysis_power / total_power

    positive_probabilities = power_probabilities[power_probabilities > 0.0]

    spectral_entropy = float(
        -np.sum(positive_probabilities * np.log2(positive_probabilities))
        / np.log2(power_probabilities.size)
    )

    return {
        "dominant_frequency_hz": dominant_frequency,
        "spectral_centroid_hz": spectral_centroid,
        "spectral_bandwidth_hz": spectral_bandwidth,
        "spectral_entropy": spectral_entropy,
    }
