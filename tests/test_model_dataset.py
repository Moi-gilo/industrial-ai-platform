import numpy as np
import pandas as pd
import pytest

from src.models.model_dataset import (
    MODEL_FEATURE_COLUMNS,
    prepare_model_splits,
)


def create_example_tables():
    window_ids = [
        "window_0000",
        "window_0001",
        "window_0002",
        "window_0003",
        "window_0004",
        "window_0005",
    ]

    feature_data = {
        "window_id": window_ids,
    }

    for feature_index, feature_name in enumerate(MODEL_FEATURE_COLUMNS):
        feature_data[feature_name] = (
            np.arange(
                len(window_ids),
                dtype=np.float64,
            )
            + feature_index
        )

    feature_table = pd.DataFrame(feature_data)

    metadata = pd.DataFrame(
        {
            "window_id": window_ids,
            "label": [
                "normal",
                "fault",
                "normal",
                "fault",
                "normal",
                "fault",
            ],
            "split": [
                "train",
                "train",
                "validation",
                "validation",
                "test",
                "test",
            ],
        }
    )

    return feature_table, metadata


def test_prepare_model_splits():
    feature_table, metadata = create_example_tables()

    model_splits = prepare_model_splits(
        feature_table,
        metadata,
    )

    assert set(model_splits) == {
        "train",
        "validation",
        "test",
    }

    X_train, y_train = model_splits["train"]

    assert X_train.shape == (
        2,
        len(MODEL_FEATURE_COLUMNS),
    )

    assert X_train.columns.tolist() == list(MODEL_FEATURE_COLUMNS)

    assert y_train.tolist() == [
        "normal",
        "fault",
    ]


def test_prepare_model_splits_rejects_metadata_feature():
    feature_table, metadata = create_example_tables()

    feature_table["label"] = metadata["label"]

    with pytest.raises(
        ValueError,
        match="unexpected columns",
    ):
        prepare_model_splits(
            feature_table,
            metadata,
        )


def test_prepare_model_splits_rejects_missing_split():
    feature_table, metadata = create_example_tables()

    metadata.loc[
        metadata["split"] == "test",
        "split",
    ] = "validation"

    with pytest.raises(
        ValueError,
        match="Expected splits",
    ):
        prepare_model_splits(
            feature_table,
            metadata,
        )
