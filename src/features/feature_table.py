import numpy as np
import pandas as pd

from src.features.frequency_domain import (
    calculate_frequency_domain_features,
)
from src.features.time_domain import (
    calculate_time_domain_features,
)


def build_feature_table(
    windows: np.ndarray,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert signal windows into one row of features per window.
    """
    if not isinstance(windows, np.ndarray):
        raise TypeError("Windows must be a NumPy array")

    if windows.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional window array, got: {windows.shape}"
        )

    if windows.shape[0] == 0:
        raise ValueError("Windows must not be empty")

    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("Metadata must be a DataFrame")

    if metadata.empty:
        raise ValueError("Metadata must not be empty")

    if windows.shape[0] != len(metadata):
        raise ValueError(
            f"Window and metadata counts do not match: "
            f"{windows.shape[0]} != {len(metadata)}"
        )

    required_columns = {
        "window_id",
        "sampling_rate_hz",
    }

    missing_columns = required_columns - set(metadata.columns)

    if missing_columns:
        raise ValueError(
            f"Metadata is missing required columns: {sorted(missing_columns)}"
        )

    if metadata["window_id"].isna().any():
        raise ValueError("Metadata contains missing window IDs")

    if metadata["sampling_rate_hz"].isna().any():
        raise ValueError("Metadata contains missing sampling rates")

    duplicate_window_ids = metadata.loc[
        metadata["window_id"].duplicated(),
        "window_id",
    ].tolist()

    if duplicate_window_ids:
        raise ValueError(
            f"Metadata contains duplicate window IDs: {duplicate_window_ids}"
        )

    feature_rows = []

    metadata_records = metadata.itertuples(index=False)

    for window, metadata_record in zip(
        windows,
        metadata_records,
        strict=True,
    ):
        try:
            time_features = calculate_time_domain_features(window)

            frequency_features = calculate_frequency_domain_features(
                window,
                metadata_record.sampling_rate_hz,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Feature extraction failed for window "
                f"'{metadata_record.window_id}': {error}"
            ) from error

        feature_rows.append(
            {
                "window_id": metadata_record.window_id,
                **time_features,
                **frequency_features,
            }
        )

    feature_table = pd.DataFrame(feature_rows)

    return feature_table
