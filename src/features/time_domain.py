import numpy as np
from scipy.stats import kurtosis, skew


def calculate_time_domain_features(
    window: np.ndarray,
) -> dict[str, float]:
    """
    Calculate time-domain features for one signal window.
    """
    if not isinstance(window, np.ndarray):
        raise TypeError("Window must be a NumPy array")

    if window.ndim != 1:
        raise ValueError(f"Expected a one-dimensional window, got: {window.shape}")

    if window.size == 0:
        raise ValueError("Window must not be empty")

    if not np.issubdtype(window.dtype, np.number):
        raise TypeError("Window must contain numeric values")

    if not np.isfinite(window).all():
        raise ValueError("Window must contain only finite values")

    numeric_window = window.astype(
        np.float64,
        copy=False,
    )

    mean = float(np.mean(numeric_window))

    standard_deviation = float(np.std(numeric_window))

    if standard_deviation == 0.0:
        raise ValueError("Window must not be constant")

    rms = float(np.sqrt(np.mean(np.square(numeric_window))))

    peak_to_peak = float(np.ptp(numeric_window))

    absolute_peak = float(np.max(np.abs(numeric_window)))

    skewness = float(
        skew(
            numeric_window,
            bias=True,
        )
    )

    kurtosis_value = float(
        kurtosis(
            numeric_window,
            fisher=False,
            bias=True,
        )
    )

    crest_factor = float(absolute_peak / rms)

    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "rms": rms,
        "peak_to_peak": peak_to_peak,
        "absolute_peak": absolute_peak,
        "skewness": skewness,
        "kurtosis": kurtosis_value,
        "crest_factor": crest_factor,
    }


if __name__ == "__main__":
    example_window = np.array(
        [
            1.0,
            -1.0,
            1.0,
            -1.0,
        ]
    )

    features = calculate_time_domain_features(example_window)

    print(features)
