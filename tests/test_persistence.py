import numpy as np
import pandas as pd

from src.models.baselines import (
    train_logistic_regression,
)
from src.models.deep_learning import train_raw_signal_mlp
from src.models.persistence import (
    load_model_artifact,
    load_raw_signal_model_artifact,
    save_model_artifact,
    save_raw_signal_model_artifact,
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


def test_raw_signal_model_artifact_round_trip(tmp_path):
    X_train = np.vstack([np.full((10, 8), -1.0), np.full((10, 8), 1.0)])
    y_train = pd.Series(["normal"] * 10 + ["fault"] * 10)
    model = train_raw_signal_mlp(
        X_train,
        y_train,
        hidden_layer_sizes=(4, 2),
        max_iter=20,
        early_stopping=False,
    )
    artifact_path = tmp_path / "cwru_raw_signal_mlp.joblib"

    saved_path = save_raw_signal_model_artifact(
        model=model,
        artifact_path=artifact_path,
        model_name="raw_signal_mlp",
        window_size=8,
        stride=4,
        sampling_rate_hz=12000,
        training_config={"hidden_layer_sizes": [4, 2]},
    )
    artifact = load_raw_signal_model_artifact(saved_path)

    np.testing.assert_array_equal(
        artifact["model"].predict(X_train), model.predict(X_train)
    )
    assert artifact["artifact_version"] == "1.5"
    assert artifact["input_kind"] == "raw_signal_window"
    assert artifact["input_shape"] == [8]
