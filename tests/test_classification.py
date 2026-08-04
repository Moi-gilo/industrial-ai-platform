import numpy as np
import pandas as pd
import pytest

from src.evaluation.classification import (
    build_classification_report_table,
    build_confusion_matrix_table,
    calculate_classification_metrics,
)


def test_calculate_classification_metrics():
    y_true = pd.Series(
        [
            "normal",
            "normal",
            "fault",
            "fault",
        ]
    )

    y_pred = np.array(
        [
            "normal",
            "normal",
            "normal",
            "normal",
        ]
    )

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    assert metrics["accuracy"] == pytest.approx(0.5)

    assert metrics["balanced_accuracy"] == pytest.approx(0.5)

    assert metrics["macro_f1"] == pytest.approx(1.0 / 3.0)


def test_classification_metrics_rejects_count_mismatch():
    y_true = pd.Series(
        [
            "normal",
            "fault",
        ]
    )

    y_pred = np.array(
        [
            "normal",
        ]
    )

    with pytest.raises(
        ValueError,
        match="label counts do not match",
    ):
        calculate_classification_metrics(
            y_true,
            y_pred,
        )


def test_build_confusion_matrix_table():
    y_true = np.array(
        [
            "normal",
            "normal",
            "ball",
            "ball",
            "inner_race",
        ]
    )

    y_pred = np.array(
        [
            "normal",
            "ball",
            "ball",
            "normal",
            "inner_race",
        ]
    )

    result = build_confusion_matrix_table(
        y_true,
        y_pred,
    )

    expected = pd.DataFrame(
        [
            [1, 0, 1],
            [0, 1, 0],
            [1, 0, 1],
        ],
        index=pd.Index(
            [
                "ball",
                "inner_race",
                "normal",
            ],
            name="actual",
        ),
        columns=pd.Index(
            [
                "ball",
                "inner_race",
                "normal",
            ],
            name="predicted",
        ),
    )

    pd.testing.assert_frame_equal(
        result,
        expected,
    )


def test_build_classification_report_table():
    y_true = np.array(
        [
            "normal",
            "normal",
            "fault",
            "fault",
        ]
    )

    y_pred = np.array(
        [
            "normal",
            "normal",
            "normal",
            "fault",
        ]
    )

    result = build_classification_report_table(
        y_true,
        y_pred,
    )

    assert result.index.tolist() == [
        "fault",
        "normal",
        "macro avg",
        "weighted avg",
    ]

    assert result.columns.tolist() == [
        "precision",
        "recall",
        "f1-score",
        "support",
    ]

    assert result.loc[
        "fault",
        "precision",
    ] == pytest.approx(1.0)

    assert result.loc[
        "fault",
        "recall",
    ] == pytest.approx(0.5)

    assert result.loc[
        "normal",
        "precision",
    ] == pytest.approx(2.0 / 3.0)

    assert result.loc[
        "normal",
        "support",
    ] == pytest.approx(2.0)
