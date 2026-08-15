import numpy as np
import pandas as pd
import pytest

from src.evaluation.probability import (
    build_calibration_table,
    build_confidence_summary_table,
    build_error_table,
    build_prediction_analysis_table,
    calculate_probability_metrics,
)


def _example_predictions():
    labels = pd.Series(["a", "b", "c", "a"])
    classes = np.array(["a", "b", "c"])
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.7, 0.2],
            [0.1, 0.2, 0.7],
            [0.2, 0.7, 0.1],
        ]
    )
    return labels, probabilities, classes


def test_probability_metrics_and_prediction_analysis():
    labels, probabilities, classes = _example_predictions()

    metrics = calculate_probability_metrics(labels, probabilities, classes)
    predictions = build_prediction_analysis_table(
        labels,
        probabilities,
        classes,
        window_ids=pd.Series(["w0", "w1", "w2", "w3"]),
    )

    assert metrics["log_loss"] > 0
    assert 0 <= metrics["macro_roc_auc_ovr"] <= 1
    assert metrics["multiclass_brier"] > 0
    assert metrics["expected_calibration_error"] == pytest.approx(0.075)
    assert predictions["correct"].tolist() == [True, True, True, False]
    assert predictions.loc[0, "confidence"] == pytest.approx(0.8)
    assert predictions.loc[0, "margin"] == pytest.approx(0.7)

    calibration = build_calibration_table(predictions, n_bins=5)
    confidence = build_confidence_summary_table(predictions)
    errors = build_error_table(predictions)

    assert calibration["count"].sum() == 4
    assert confidence.loc["incorrect", "count"] == 1
    assert errors["window_id"].tolist() == ["w3"]


def test_probability_metrics_rejects_rows_that_do_not_sum_to_one():
    labels, probabilities, classes = _example_predictions()
    probabilities[0] = [0.5, 0.1, 0.1]

    with pytest.raises(ValueError, match="sum to one"):
        calculate_probability_metrics(labels, probabilities, classes)
