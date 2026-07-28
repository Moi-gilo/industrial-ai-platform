import numpy as np


def window_signal(
    signal: np.ndarray,
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(signal, np.ndarray):
        raise TypeError("Signal must be a NumPy array")

    if signal.ndim != 1:
        raise ValueError(f"Expected a one-dimensional signal, got: {signal.shape}")

    if not isinstance(window_size, int):
        raise TypeError("Window size must be an integer")

    if window_size <= 0:
        raise ValueError("Window size must be greater than zero")

    if not isinstance(stride, int):
        raise TypeError("Stride must be an integer")

    if stride <= 0:
        raise ValueError("Stride must be greater than zero")

    if signal.size < window_size:
        raise ValueError(
            f"Signal length {signal.size} is smaller than window size {window_size}"
        )

    start_indices = np.arange(0, signal.size - window_size + 1, stride)

    window_list = []

    for start in start_indices:
        end = start + window_size
        window = signal[start:end]
        window_list.append(window)

    windows = np.stack(window_list)

    return windows, start_indices
