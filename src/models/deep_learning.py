import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


def _validate_raw_signal_training_data(
    X_train: np.ndarray,
    y_train: pd.Series,
) -> None:
    if not isinstance(X_train, np.ndarray):
        raise TypeError("Raw-signal training features must be a NumPy array")

    if not isinstance(y_train, pd.Series):
        raise TypeError("Training labels must be a Series")

    if X_train.ndim != 2:
        raise ValueError("Raw-signal training features must be two-dimensional")

    if X_train.shape[0] == 0 or X_train.shape[1] == 0:
        raise ValueError("Raw-signal training features must not be empty")

    if y_train.empty:
        raise ValueError("Training labels must not be empty")

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training feature and label counts do not match: "
            f"{len(X_train)} != {len(y_train)}"
        )

    if not np.issubdtype(X_train.dtype, np.number):
        raise TypeError("Raw-signal training features must be numeric")

    if not np.isfinite(X_train).all():
        raise ValueError(
            "Raw-signal training features contain missing or infinite values"
        )

    if y_train.isna().any():
        raise ValueError("Training labels contain missing values")

    if y_train.nunique() < 2:
        raise ValueError("Training labels must contain at least two classes")


def train_raw_signal_mlp(
    X_train: np.ndarray,
    y_train: pd.Series,
    hidden_layer_sizes: tuple[int, ...] = (64, 32, 16),
    max_iter: int = 80,
    random_state: int = 42,
    early_stopping: bool = True,
) -> Pipeline:
    """Train a class-balanced deep MLP directly on vibration windows."""
    _validate_raw_signal_training_data(X_train, y_train)

    if not hidden_layer_sizes or any(
        not isinstance(size, int) or isinstance(size, bool) or size <= 0
        for size in hidden_layer_sizes
    ):
        raise ValueError("Hidden-layer sizes must be positive integers")

    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")

    classifier = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=hidden_layer_sizes,
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    batch_size=min(64, len(X_train)),
                    learning_rate_init=1e-3,
                    max_iter=max_iter,
                    shuffle=True,
                    random_state=random_state,
                    early_stopping=early_stopping,
                    validation_fraction=0.15,
                    n_iter_no_change=10,
                ),
            ),
        ]
    )

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    classifier.fit(
        X_train,
        y_train,
        classifier__sample_weight=sample_weights,
    )

    return classifier


def count_mlp_parameters(model: Pipeline) -> int:
    """Count fitted MLP weights and biases."""
    if not isinstance(model, Pipeline):
        raise TypeError("Model must be a scikit-learn Pipeline")

    classifier = model.named_steps.get("classifier")

    if not isinstance(classifier, MLPClassifier):
        raise TypeError("Pipeline classifier must be an MLPClassifier")

    if not hasattr(classifier, "coefs_"):
        raise ValueError("MLP model must be fitted")

    return int(
        sum(weights.size for weights in classifier.coefs_)
        + sum(biases.size for biases in classifier.intercepts_)
    )
