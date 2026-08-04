import numpy as np
import pandas as pd

MODEL_FEATURE_COLUMNS = (
    "mean",
    "standard_deviation",
    "rms",
    "peak_to_peak",
    "absolute_peak",
    "skewness",
    "kurtosis",
    "crest_factor",
    "dominant_frequency_hz",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_entropy",
)


def prepare_model_splits(
    feature_table: pd.DataFrame,
    metadata: pd.DataFrame,
) -> dict[
    str,
    tuple[pd.DataFrame, pd.Series],
]:
    """
    Prepare train, validation, and test data for ML models.
    """
    if not isinstance(feature_table, pd.DataFrame):
        raise TypeError("Feature table must be a DataFrame")

    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("Metadata must be a DataFrame")

    if feature_table.empty:
        raise ValueError("Feature table must not be empty")

    if metadata.empty:
        raise ValueError("Metadata must not be empty")

    if len(feature_table) != len(metadata):
        raise ValueError(
            f"Feature and metadata counts do not match: "
            f"{len(feature_table)} != {len(metadata)}"
        )

    expected_feature_columns = set(MODEL_FEATURE_COLUMNS)

    expected_feature_columns.add("window_id")

    missing_feature_columns = expected_feature_columns - set(feature_table.columns)

    if missing_feature_columns:
        raise ValueError(
            f"Feature table is missing columns: {sorted(missing_feature_columns)}"
        )

    unexpected_feature_columns = set(feature_table.columns) - expected_feature_columns

    if unexpected_feature_columns:
        raise ValueError(
            f"Feature table contains unexpected columns: "
            f"{sorted(unexpected_feature_columns)}"
        )

    required_metadata_columns = {
        "window_id",
        "label",
        "split",
    }

    missing_metadata_columns = required_metadata_columns - set(metadata.columns)

    if missing_metadata_columns:
        raise ValueError(
            f"Metadata is missing required columns: {sorted(missing_metadata_columns)}"
        )

    if feature_table["window_id"].isna().any():
        raise ValueError("Feature table contains missing window IDs")

    if metadata["window_id"].isna().any():
        raise ValueError("Metadata contains missing window IDs")

    if metadata["label"].isna().any():
        raise ValueError("Metadata contains missing labels")

    if metadata["split"].isna().any():
        raise ValueError("Metadata contains missing split values")

    if feature_table["window_id"].duplicated().any():
        raise ValueError("Feature table contains duplicate window IDs")

    if metadata["window_id"].duplicated().any():
        raise ValueError("Metadata contains duplicate window IDs")

    feature_id_set = set(feature_table["window_id"])

    metadata_id_set = set(metadata["window_id"])

    if feature_id_set != metadata_id_set:
        raise ValueError(
            "Feature table and metadata do not contain the same window IDs"
        )

    non_numeric_columns = [
        column
        for column in MODEL_FEATURE_COLUMNS
        if not pd.api.types.is_numeric_dtype(feature_table[column])
    ]

    if non_numeric_columns:
        raise TypeError(f"Model features must be numeric: {non_numeric_columns}")

    model_features = feature_table.loc[
        :,
        list(MODEL_FEATURE_COLUMNS),
    ]

    if model_features.isna().any().any():
        raise ValueError("Model features contain missing values")

    if not np.isfinite(model_features.to_numpy()).all():
        raise ValueError("Model features contain infinite values")

    expected_split_names = (
        "train",
        "validation",
        "test",
    )

    actual_split_names = set(metadata["split"].unique())

    if actual_split_names != set(expected_split_names):
        raise ValueError(
            f"Expected splits "
            f"{sorted(expected_split_names)}, got "
            f"{sorted(actual_split_names)}"
        )

    model_table = metadata[
        [
            "window_id",
            "label",
            "split",
        ]
    ].merge(
        feature_table,
        on="window_id",
        how="inner",
        validate="one_to_one",
        sort=False,
    )

    model_splits = {}

    for split_name in expected_split_names:
        split_mask = model_table["split"] == split_name

        split_table = model_table.loc[split_mask]

        if split_table.empty:
            raise ValueError(f"Split '{split_name}' must not be empty")

        features = (
            split_table.loc[
                :,
                list(MODEL_FEATURE_COLUMNS),
            ]
            .reset_index(drop=True)
            .copy()
        )

        labels = split_table["label"].reset_index(drop=True).copy()

        model_splits[split_name] = (
            features,
            labels,
        )

    return model_splits
