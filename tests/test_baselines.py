import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.models.baselines import (
    train_dummy_classifier,
    train_logistic_regression,
    train_random_forest,
)


def test_train_dummy_classifier_predicts_majority_class():
    X_train = pd.DataFrame(
        {
            "feature_1": [
                1.0,
                2.0,
                3.0,
                4.0,
            ],
            "feature_2": [
                5.0,
                6.0,
                7.0,
                8.0,
            ],
        }
    )

    y_train = pd.Series(
        [
            "normal",
            "normal",
            "normal",
            "fault",
        ]
    )

    classifier = train_dummy_classifier(
        X_train,
        y_train,
    )

    predictions = classifier.predict(X_train)

    assert predictions.tolist() == [
        "normal",
        "normal",
        "normal",
        "normal",
    ]


def test_train_dummy_classifier_rejects_count_mismatch():
    X_train = pd.DataFrame(
        {
            "feature": [
                1.0,
                2.0,
            ],
        }
    )

    y_train = pd.Series(
        [
            "normal",
        ]
    )

    with pytest.raises(
        ValueError,
        match="counts do not match",
    ):
        train_dummy_classifier(
            X_train,
            y_train,
        )


def test_train_logistic_regression_uses_scaling_pipeline():
    X_train = pd.DataFrame(
        {
            "feature_1": [
                -2.0,
                -1.0,
                -2.0,
                -1.0,
                1.0,
                2.0,
                1.0,
                2.0,
            ],
            "feature_2": [
                -1.0,
                -2.0,
                -2.0,
                -1.0,
                1.0,
                1.0,
                2.0,
                2.0,
            ],
        }
    )

    y_train = pd.Series(
        [
            "normal",
            "normal",
            "normal",
            "normal",
            "fault",
            "fault",
            "fault",
            "fault",
        ]
    )

    classifier = train_logistic_regression(
        X_train,
        y_train,
    )

    predictions = classifier.predict(X_train)

    assert isinstance(
        classifier,
        Pipeline,
    )

    assert list(classifier.named_steps) == [
        "scaler",
        "classifier",
    ]

    np.testing.assert_allclose(
        classifier.named_steps["scaler"].mean_,
        X_train.mean().to_numpy(),
    )

    assert predictions.tolist() == (y_train.tolist())


def test_train_random_forest_returns_fitted_classifier():
    X_train = pd.DataFrame(
        {
            "feature_1": [
                -2.0,
                -1.0,
                -2.0,
                -1.0,
                1.0,
                2.0,
                1.0,
                2.0,
            ],
            "feature_2": [
                -1.0,
                -2.0,
                -2.0,
                -1.0,
                1.0,
                1.0,
                2.0,
                2.0,
            ],
        }
    )

    y_train = pd.Series(
        [
            "normal",
            "normal",
            "normal",
            "normal",
            "fault",
            "fault",
            "fault",
            "fault",
        ]
    )

    classifier = train_random_forest(
        X_train,
        y_train,
    )

    predictions = classifier.predict(X_train)

    assert isinstance(
        classifier,
        RandomForestClassifier,
    )

    assert classifier.n_estimators == 300
    assert classifier.class_weight == "balanced_subsample"
    assert classifier.random_state == 42
    assert classifier.n_features_in_ == X_train.shape[1]
    assert predictions.shape == (len(y_train),)
