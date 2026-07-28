import pandas as pd


def assign_load_based_splits(
    metadata: pd.DataFrame,
    load_to_split: dict[int, str],
) -> pd.DataFrame:
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("Metadata must be a DataFrame")

    if metadata.empty:
        raise ValueError("Metadata must not be empty")

    required_columns = {"window_id", "group_id", "label", "load_hp"}

    missing_columns = required_columns - set(metadata.columns)

    if missing_columns:
        raise ValueError(
            f"Metadata is missing required data: {sorted(missing_columns)}"
        )

    if not isinstance(load_to_split, dict):
        raise TypeError("Load_to_split mapping must be a dictionary")

    if not load_to_split:
        raise ValueError("Load_to_split mapping must not be empty")

    split_metadata = metadata.copy()

    split_metadata["split"] = split_metadata["load_hp"].map(load_to_split)

    missing_split_mask = split_metadata["split"].isna()

    if missing_split_mask.any():
        unmapped_loads = (
            split_metadata.loc[missing_split_mask, "load_hp"].unique().tolist()
        )

        raise ValueError(
            f"Load values are missing split assignments: {sorted(unmapped_loads)}"
        )

    expected_splits = {
        "train",
        "validation",
        "test",
    }

    actual_splits = set(split_metadata["split"].unique())

    if actual_splits != expected_splits:
        raise ValueError(
            f"Expected splits {sorted(expected_splits)}, got {sorted(actual_splits)}"
        )

    split_counts_per_group = split_metadata.groupby("group_id")["split"].nunique()

    leaking_groups = split_counts_per_group[split_counts_per_group > 1].index.tolist()

    if leaking_groups:
        raise ValueError(f"Groups appear in multiple splits: {leaking_groups}")

    expected_labels = set(split_metadata["label"].unique())

    for split_name in sorted(expected_splits):
        split_mask = split_metadata["split"] == split_name

        actual_labels = set(split_metadata.loc[split_mask, "label"].unique())

        missing_labels = expected_labels - actual_labels

        if missing_labels:
            raise ValueError(
                f"Split '{split_name}' is missing labels: {sorted(missing_labels)}"
            )

    return split_metadata


if __name__ == "__main__":
    from src.datasets.cwru_dataset import build_cwru_window_dataset

    windows, metadata = build_cwru_window_dataset(
        "data/metadata/cwru_manifest.csv",
        "data/raw/cwru",
        2048,
        1024,
    )

    load_to_split = {
        0: "train",
        1: "train",
        2: "validation",
        3: "test",
    }

    split_metadata = assign_load_based_splits(
        metadata,
        load_to_split,
    )

    print("Windows shape:", windows.shape)
    print(split_metadata["split"].value_counts())
