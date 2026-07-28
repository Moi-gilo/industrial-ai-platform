import numpy as np

from src.loaders.cwru import load_cwru_file


def signal_quality_summary(signal: np.ndarray) -> dict:
    if not isinstance(signal, np.ndarray):
        raise TypeError("Signal must be a NumPy array")

    if signal.ndim != 1:
        raise ValueError(f"Expected a one-dimensional signal, got: {signal.shape}")

    if signal.size == 0:
        raise ValueError("Signal must not be empty")

    if not np.issubdtype(signal.dtype, np.number):
        raise TypeError(f"Signal must contain numeric values, got {signal.dtype}")

    sample_count = int(signal.size)
    dtype = str(signal.dtype)
    ndim = int(signal.ndim)
    nan_count = int(np.isnan(signal).sum())
    inf_count = int(np.isinf(signal).sum())
    finite_count = int(np.isfinite(signal).sum())
    finite_ratio = finite_count / signal.size
    finite_signal = signal[np.isfinite(signal)]

    if finite_count == 0:
        min_value = None
        max_value = None
        mean_value = None
        std_value = None
        is_constant = None
    else:
        min_value = float(np.min(finite_signal))
        max_value = float(np.max(finite_signal))
        mean_value = float(np.mean(finite_signal))
        std_value = float(np.std(finite_signal))
        is_constant = bool(np.ptp(finite_signal) == 0)

    is_valid = finite_count == sample_count and is_constant is False

    return {
        "sample_count": sample_count,
        "dtype": dtype,
        "ndim": ndim,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "finite_count": finite_count,
        "finite_ratio": finite_ratio,
        "min_value": min_value,
        "max_value": max_value,
        "mean_value": mean_value,
        "std_value": std_value,
        "is_constant": is_constant,
        "is_valid": is_valid,
    }


if __name__ == "__main__":
    record = load_cwru_file("data/raw/cwru/105.mat")
    summary = signal_quality_summary(record["signal"])
    print(summary)
