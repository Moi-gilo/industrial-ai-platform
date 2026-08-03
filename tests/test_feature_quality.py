import pandas as pd
import pytest

from src.analysis.feature_quality import (
    calculate_label_feature_medians,
    summarize_feature_quality,
)


def create_example_tables():
    feature_table = pd.DataFrame(
        {
            "window_id": [
                "window_0000",
                "window_0001",
                "window_0002",
            ],
            "rms": [
                1.0,
                3.0,
                10.0,
            ],
            "kurtosis": [
                2.0,
                4.0,
                8.0,
            ],
            "constant_feature": [
                5.0,
                5.0,
                5.0,
            ],
        }
    )

    metadata = pd.DataFrame(
        {
            "window_id": [
                "window_0000",
                "window_0001",
                "window_0002",
            ],
            "label": [
                "normal",
                "normal",
                "fault",
            ],
            "split": [
                "train",
                "train",
                "test",
            ],
        }
    )

    return feature_table, metadata


def test_summarize_feature_quality():
    feature_table, metadata = create_example_tables()

    summary = summarize_feature_quality(
        feature_table,
        metadata,
    )

    assert summary == {
        "row_count": 3,
        "feature_count": 3,
        "missing_value_count": 0,
        "infinite_value_count": 0,
        "constant_feature_count": 1,
        "window_ids_aligned": True,
    }


def test_calculate_label_feature_medians():
    feature_table, metadata = create_example_tables()

    medians = calculate_label_feature_medians(
        feature_table,
        metadata,
    )

    assert medians.loc[
        "normal",
        "rms",
    ] == pytest.approx(2.0)

    assert medians.loc[
        "normal",
        "kurtosis",
    ] == pytest.approx(3.0)

    assert medians.loc[
        "fault",
        "rms",
    ] == pytest.approx(10.0)


def test_feature_quality_rejects_mismatched_ids():
    feature_table, metadata = create_example_tables()

    metadata.loc[
        0,
        "window_id",
    ] = "unknown_window"

    with pytest.raises(
        ValueError,
        match="do not contain the same window IDs",
    ):
        summarize_feature_quality(
            feature_table,
            metadata,
        )
