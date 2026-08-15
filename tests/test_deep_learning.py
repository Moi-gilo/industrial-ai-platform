import numpy as np
import pandas as pd
import pytest

from src.models.deep_learning import count_mlp_parameters, train_raw_signal_mlp


def test_train_raw_signal_mlp_is_reproducible_and_probabilistic():
    rng = np.random.default_rng(42)
    class_a = rng.normal(-2.0, 0.2, size=(30, 8))
    class_b = rng.normal(2.0, 0.2, size=(30, 8))
    X_train = np.vstack([class_a, class_b])
    y_train = pd.Series(["a"] * 30 + ["b"] * 30)

    first_model = train_raw_signal_mlp(
        X_train,
        y_train,
        hidden_layer_sizes=(8, 4),
        max_iter=100,
        early_stopping=False,
    )
    second_model = train_raw_signal_mlp(
        X_train,
        y_train,
        hidden_layer_sizes=(8, 4),
        max_iter=100,
        early_stopping=False,
    )

    np.testing.assert_array_equal(
        first_model.predict(X_train), second_model.predict(X_train)
    )
    np.testing.assert_allclose(first_model.predict_proba(X_train).sum(axis=1), 1.0)
    assert first_model.score(X_train, y_train) > 0.95
    assert count_mlp_parameters(first_model) == 113


def test_train_raw_signal_mlp_rejects_invalid_hidden_layers():
    X_train = np.ones((4, 3))
    y_train = pd.Series(["a", "a", "b", "b"])

    with pytest.raises(ValueError, match="Hidden-layer sizes"):
        train_raw_signal_mlp(X_train, y_train, hidden_layer_sizes=(4, 0))
