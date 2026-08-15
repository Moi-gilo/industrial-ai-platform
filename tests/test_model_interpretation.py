import numpy as np
import pandas as pd
import pytest

from src.analysis.model_interpretation import (
    build_logistic_coefficient_table,
    build_mlp_input_weight_summary,
)
from src.models.baselines import train_logistic_regression
from src.models.deep_learning import train_raw_signal_mlp


def test_build_logistic_coefficient_table():
    X_train = pd.DataFrame(
        {
            "rms": [-2.0, -1.0, 1.0, 2.0, 0.0, 0.1],
            "kurtosis": [-1.0, -2.0, 2.0, 1.0, 0.0, 0.2],
        }
    )
    y_train = pd.Series(["a", "a", "b", "b", "c", "c"])
    model = train_logistic_regression(X_train, y_train)

    table = build_logistic_coefficient_table(model, tuple(X_train.columns))

    assert len(table) == 6
    assert set(table["class"]) == {"a", "b", "c"}
    assert set(table["rank_within_class"]) == {1, 2}


def test_build_mlp_input_weight_summary():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(40, 8))
    y_train = pd.Series(["a"] * 20 + ["b"] * 20)
    model = train_raw_signal_mlp(
        X_train,
        y_train,
        hidden_layer_sizes=(4, 2),
        max_iter=5,
        early_stopping=False,
    )

    table = build_mlp_input_weight_summary(
        model,
        window_size=8,
        sampling_rate_hz=1000,
        segment_count=4,
    )

    assert table["start_sample"].tolist() == [0, 2, 4, 6]
    assert table["end_sample"].tolist() == [2, 4, 6, 8]
    assert table["importance_share"].sum() == pytest.approx(1.0)
