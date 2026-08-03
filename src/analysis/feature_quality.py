import numpy as np
import pandas as pd


def _validate_feature_inputs(
    feature_table: pd.DataFrame,
    metadata: pd.DataFrame,
) -> list[str]:
    """
    Validate feature and metadata tables.
    """
    if not isinstance(feature_table, pd.DataFrame):
        raise TypeError("Feature table must be a DataFrame")

    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("Metadata must be a DataFrame")

    if feature_table.empty:
        raise ValueError("Feature table must not be empty")

    if metadata.empty:
        raise ValueError("Metadata must not be empty")

    if "window_id" not in feature_table.columns:
        raise ValueError("Feature table is missing window_id")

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

    if len(feature_table) != len(metadata):
        raise ValueError(
            f"Feature and metadata counts do not match: "
            f"{len(feature_table)} != {len(metadata)}"
        )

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

    feature_columns = [
        column for column in feature_table.columns if column != "window_id"
    ]

    if not feature_columns:
        raise ValueError("Feature table contains no feature columns")

    non_numeric_columns = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(feature_table[column])
    ]

    if non_numeric_columns:
        raise TypeError(f"Feature columns must be numeric: {non_numeric_columns}")

    return feature_columns


def summarize_feature_quality(
    feature_table: pd.DataFrame,
    metadata: pd.DataFrame,
) -> dict[str, int | bool]:
    """
    Summarize the quality of an extracted feature table.
    """
    feature_columns = _validate_feature_inputs(
        feature_table,
        metadata,
    )

    numeric_features = feature_table[feature_columns]

    missing_value_count = int(numeric_features.isna().sum().sum())

    infinite_value_count = int(np.isinf(numeric_features.to_numpy()).sum())

    constant_feature_count = int((numeric_features.nunique(dropna=False) <= 1).sum())

    window_ids_aligned = bool(feature_table["window_id"].equals(metadata["window_id"]))

    return {
        "row_count": len(feature_table),
        "feature_count": len(feature_columns),
        "missing_value_count": missing_value_count,
        "infinite_value_count": infinite_value_count,
        "constant_feature_count": constant_feature_count,
        "window_ids_aligned": window_ids_aligned,
    }


def calculate_label_feature_medians(
    feature_table: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate median feature values for each label.
    """
    feature_columns = _validate_feature_inputs(
        feature_table,
        metadata,
    )

    label_metadata = metadata[
        [
            "window_id",
            "label",
        ]
    ]

    analysis_table = label_metadata.merge(
        feature_table,
        on="window_id",
        how="inner",
        validate="one_to_one",
    )

    label_medians = analysis_table.groupby(
        "label",
        sort=True,
    )[feature_columns].median()

    return label_medians
