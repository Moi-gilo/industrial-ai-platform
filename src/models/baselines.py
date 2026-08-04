import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _validate_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> None:
    """
    Validate model training features and labels.
    """
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("Training features must be a DataFrame")

    if not isinstance(y_train, pd.Series):
        raise TypeError("Training labels must be a Series")

    if X_train.empty:
        raise ValueError("Training features must not be empty")

    if y_train.empty:
        raise ValueError("Training labels must not be empty")

    if len(X_train) != len(y_train):
        raise ValueError(
            f"Training feature and label counts "
            f"do not match: "
            f"{len(X_train)} != {len(y_train)}"
        )

    non_numeric_columns = [
        column
        for column in X_train.columns
        if not pd.api.types.is_numeric_dtype(X_train[column])
    ]

    if non_numeric_columns:
        raise TypeError(f"Training features must be numeric: {non_numeric_columns}")

    if X_train.isna().any().any():
        raise ValueError("Training features contain missing values")

    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError("Training features contain infinite values")

    if y_train.isna().any():
        raise ValueError("Training labels contain missing values")


def train_dummy_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> DummyClassifier:
    """
    Train a majority-class dummy classifier.
    """
    _validate_training_data(
        X_train,
        y_train,
    )

    classifier = DummyClassifier(strategy="most_frequent")

    classifier.fit(
        X_train,
        y_train,
    )

    return classifier


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """
    Train a scaled and class-balanced logistic regression model.
    """
    _validate_training_data(
        X_train,
        y_train,
    )

    classifier = Pipeline(
        steps=[
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=2000,
                ),
            ),
        ]
    )

    classifier.fit(
        X_train,
        y_train,
    )

    return classifier


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:
    """
    Train a class-balanced random forest classifier.
    """
    _validate_training_data(
        X_train,
        y_train,
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    classifier.fit(
        X_train,
        y_train,
    )

    return classifier
