import numpy as np
import pandas as pd

from src.models.baselines import (
    train_logistic_regression,
)
from src.models.persistence import (
    load_model_artifact,
    save_model_artifact,
)


def test_model_artifact_round_trip(tmp_path):
    X_train = pd.DataFrame(
        {
            "feature_1": [
                -2.0,
                -1.0,
                1.0,
                2.0,
            ],
            "feature_2": [
                -1.0,
                -2.0,
                1.0,
                2.0,
            ],
        }
    )

    y_train = pd.Series(
        [
            "normal",
            "normal",
            "fault",
            "fault",
        ]
    )

    model = train_logistic_regression(
        X_train,
        y_train,
    )

    artifact_path = tmp_path / "cwru_logistic_regression.joblib"

    saved_path = save_model_artifact(
        model=model,
        artifact_path=artifact_path,
        model_name="logistic_regression",
        feature_columns=tuple(X_train.columns),
        window_size=2048,
        stride=1024,
        sampling_rate_hz=12000,
    )

    artifact = load_model_artifact(saved_path)

    loaded_model = artifact["model"]

    original_predictions = model.predict(X_train)

    loaded_predictions = loaded_model.predict(X_train)

    np.testing.assert_array_equal(
        loaded_predictions,
        original_predictions,
    )

    assert saved_path.is_file()

    assert artifact["model_name"] == ("logistic_regression")

    assert artifact["feature_columns"] == [
        "feature_1",
        "feature_2",
    ]

    assert artifact["window_size"] == 2048
    assert artifact["stride"] == 1024
    assert artifact["sampling_rate_hz"] == 12000

    assert artifact["classes"] == [
        "fault",
        "normal",
    ]
