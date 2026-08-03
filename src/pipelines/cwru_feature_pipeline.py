from pathlib import Path

import pandas as pd

from src.analysis.feature_quality import (
    calculate_label_feature_medians,
    summarize_feature_quality,
)
from src.datasets.cwru_dataset import (
    build_cwru_window_dataset,
)
from src.datasets.splitting import (
    assign_load_based_splits,
)
from src.features.feature_table import (
    build_feature_table,
)


def build_cwru_feature_dataset(
    manifest_path: str | Path,
    data_dir: str | Path,
    window_size: int,
    stride: int,
    load_to_split: dict[int, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build CWRU features and aligned split metadata.
    """
    windows, metadata = build_cwru_window_dataset(
        manifest_path,
        data_dir,
        window_size,
        stride,
    )

    split_metadata = assign_load_based_splits(
        metadata,
        load_to_split,
    )

    feature_table = build_feature_table(
        windows,
        split_metadata,
    )

    feature_ids = feature_table["window_id"]
    metadata_ids = split_metadata["window_id"]

    if not feature_ids.equals(metadata_ids):
        raise RuntimeError("Feature and metadata window IDs are not aligned")

    return feature_table, split_metadata


if __name__ == "__main__":
    load_to_split = {
        0: "train",
        1: "train",
        2: "validation",
        3: "test",
    }

    features, metadata = build_cwru_feature_dataset(
        manifest_path=("data/metadata/cwru_manifest.csv"),
        data_dir="data/raw/cwru",
        window_size=2048,
        stride=1024,
        load_to_split=load_to_split,
    )

    quality_summary = summarize_feature_quality(
        features,
        metadata,
    )

    label_medians = calculate_label_feature_medians(
        features,
        metadata,
    )

    print("Feature table shape:")
    print(features.shape)

    print("\nMetadata shape:")
    print(metadata.shape)

    print("\nSplit counts:")
    print(metadata["split"].value_counts().sort_index())

    print("\nLabel counts:")
    print(metadata["label"].value_counts().sort_index())

    print("\nFeature columns:")
    print(features.columns.tolist())

    print("\nFeature quality summary:")

    for summary_name, summary_value in quality_summary.items():
        print(f"{summary_name}: {summary_value}")

    print("\nMedian features by label:")

    print(label_medians.round(4).to_string())
