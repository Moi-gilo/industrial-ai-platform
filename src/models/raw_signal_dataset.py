import numpy as np
import pandas as pd


def prepare_raw_signal_splits(
    windows: np.ndarray,
    metadata: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, pd.Series]]:
    """Prepare aligned raw-signal train, validation, and test inputs."""
    if not isinstance(windows, np.ndarray):
        raise TypeError("Windows must be a NumPy array")

    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("Metadata must be a DataFrame")

    if windows.ndim != 2:
        raise ValueError("Windows must be a two-dimensional array")

    if windows.shape[0] == 0 or windows.shape[1] == 0:
        raise ValueError("Windows must not be empty")

    if not np.issubdtype(windows.dtype, np.number):
        raise TypeError("Windows must contain numerical values")

    if not np.isfinite(windows).all():
        raise ValueError("Windows contain missing or infinite values")

    if metadata.empty:
        raise ValueError("Metadata must not be empty")

    if len(windows) != len(metadata):
        raise ValueError(
            "Window and metadata counts do not match: "
            f"{len(windows)} != {len(metadata)}"
        )

    required_columns = {"window_id", "label", "split"}
    missing_columns = required_columns - set(metadata.columns)

    if missing_columns:
        raise ValueError(
            f"Metadata is missing required columns: {sorted(missing_columns)}"
        )

    if metadata[list(required_columns)].isna().any().any():
        raise ValueError("Metadata contains missing window IDs, labels, or splits")

    if metadata["window_id"].duplicated().any():
        raise ValueError("Metadata contains duplicate window IDs")

    expected_splits = ("train", "validation", "test")
    actual_splits = set(metadata["split"].unique())

    if actual_splits != set(expected_splits):
        raise ValueError(
            f"Expected splits {sorted(expected_splits)}, got {sorted(actual_splits)}"
        )

    raw_splits = {}

    for split_name in expected_splits:
        split_mask = metadata["split"].eq(split_name).to_numpy()

        if not split_mask.any():
            raise ValueError(f"Split '{split_name}' must not be empty")

        split_windows = np.asarray(windows[split_mask], dtype=np.float64).copy()
        split_labels = metadata.loc[split_mask, "label"].reset_index(drop=True).copy()

        raw_splits[split_name] = (split_windows, split_labels)

    return raw_splits
