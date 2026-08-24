import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.features.feature_table import build_feature_table
from src.models.baselines import train_logistic_regression
from src.models.model_dataset import MODEL_FEATURE_COLUMNS
from src.models.persistence import load_model_artifact, save_model_artifact

TEST_SAMPLING_RATE_HZ = 64
TEST_WINDOW_SIZE = 32


def _build_signal(frequency_hz: float, amplitude: float, phase: float) -> np.ndarray:
    time = np.arange(TEST_WINDOW_SIZE) / TEST_SAMPLING_RATE_HZ
    return amplitude * np.sin(2.0 * np.pi * frequency_hz * time + phase)


@pytest.fixture
def inference_artifact(tmp_path):
    normal_windows = [
        _build_signal(4.0, 0.4 + index * 0.01, index * 0.03) for index in range(8)
    ]
    fault_windows = [
        _build_signal(12.0, 1.1 + index * 0.02, index * 0.04) for index in range(8)
    ]
    windows = np.vstack([normal_windows, fault_windows])
    metadata = pd.DataFrame(
        {
            "window_id": [f"train-{index}" for index in range(len(windows))],
            "sampling_rate_hz": [TEST_SAMPLING_RATE_HZ] * len(windows),
        }
    )
    feature_table = build_feature_table(windows, metadata)
    model_features = feature_table.loc[:, list(MODEL_FEATURE_COLUMNS)]
    labels = pd.Series(["normal"] * 8 + ["inner_race"] * 8)
    model = train_logistic_regression(model_features, labels)
    artifact_path = tmp_path / "api_test_model.joblib"
    save_model_artifact(
        model=model,
        artifact_path=artifact_path,
        model_name="logistic_regression",
        feature_columns=MODEL_FEATURE_COLUMNS,
        window_size=TEST_WINDOW_SIZE,
        stride=16,
        sampling_rate_hz=TEST_SAMPLING_RATE_HZ,
    )
    return {
        "path": artifact_path,
        "signal": _build_signal(4.0, 0.45, 0.02),
    }


@pytest.fixture
def api_client(inference_artifact):
    with TestClient(create_app(inference_artifact["path"])) as client:
        yield client


def _request_body(signal: np.ndarray) -> dict[str, object]:
    return {
        "sampling_rate_hz": TEST_SAMPLING_RATE_HZ,
        "signal": signal.tolist(),
    }


def test_health_and_model_info_expose_loaded_contract(api_client):
    health_response = api_client.get("/health")
    model_info_response = api_client.get("/model-info")

    assert health_response.status_code == 200
    assert health_response.json() == {
        "status": "ready",
        "api_version": "2.0.0",
        "model_name": "logistic_regression",
        "artifact_version": "1.0",
    }

    assert model_info_response.status_code == 200
    model_info = model_info_response.json()
    assert model_info["window_size"] == TEST_WINDOW_SIZE
    assert model_info["sampling_rate_hz"] == TEST_SAMPLING_RATE_HZ
    assert model_info["feature_columns"] == list(MODEL_FEATURE_COLUMNS)
    assert model_info["classes"] == ["inner_race", "normal"]
    assert len(model_info["limitations"]) == 4


def test_predict_matches_offline_feature_pipeline(api_client, inference_artifact):
    signal = inference_artifact["signal"]
    response = api_client.post("/predict", json=_request_body(signal))

    assert response.status_code == 200
    prediction = response.json()
    assert prediction["model_name"] == "logistic_regression"
    assert prediction["artifact_version"] == "1.0"
    assert set(prediction["probabilities"]) == {"inner_race", "normal"}
    assert sum(prediction["probabilities"].values()) == pytest.approx(1.0)
    assert prediction["confidence"] == pytest.approx(
        max(prediction["probabilities"].values())
    )
    assert prediction["warnings"]

    artifact = load_model_artifact(inference_artifact["path"])
    metadata = pd.DataFrame(
        {
            "window_id": ["offline-window"],
            "sampling_rate_hz": [TEST_SAMPLING_RATE_HZ],
        }
    )
    feature_table = build_feature_table(signal.reshape(1, -1), metadata)
    model_input = feature_table.loc[:, list(MODEL_FEATURE_COLUMNS)]
    offline_prediction = str(artifact["model"].predict(model_input)[0])
    offline_probabilities = artifact["model"].predict_proba(model_input)[0]

    assert prediction["predicted_class"] == offline_prediction
    for class_name, probability in zip(
        artifact["classes"],
        offline_probabilities,
        strict=True,
    ):
        assert prediction["probabilities"][class_name] == pytest.approx(probability)


def test_predict_rejects_wrong_signal_length(api_client, inference_artifact):
    body = _request_body(inference_artifact["signal"][:-1])
    response = api_client.post("/predict", json=body)

    assert response.status_code == 422
    assert response.json()["detail"] == "Expected signal length 32, got 31"


def test_predict_rejects_wrong_sampling_rate(api_client, inference_artifact):
    body = _request_body(inference_artifact["signal"])
    body["sampling_rate_hz"] = TEST_SAMPLING_RATE_HZ * 2
    response = api_client.post("/predict", json=body)

    assert response.status_code == 422
    assert response.json()["detail"] == "Expected sampling_rate_hz 64, got 128"


def test_predict_rejects_constant_signal(api_client):
    body = _request_body(np.ones(TEST_WINDOW_SIZE))
    response = api_client.post("/predict", json=body)

    assert response.status_code == 422
    assert "Window must not be constant" in response.json()["detail"]


def test_predict_rejects_non_finite_signal(api_client, inference_artifact):
    body = _request_body(inference_artifact["signal"])
    body["signal"][0] = float("nan")
    response = api_client.post(
        "/predict",
        content=json.dumps(body),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422


def test_predict_rejects_unknown_request_fields(api_client, inference_artifact):
    body = _request_body(inference_artifact["signal"])
    body["unexpected"] = True
    response = api_client.post("/predict", json=body)

    assert response.status_code == 422


def test_batch_prediction_preserves_request_order(api_client, inference_artifact):
    normal_signal = inference_artifact["signal"]
    fault_signal = _build_signal(12.0, 1.2, 0.01)
    response = api_client.post(
        "/predict/batch",
        json={
            "windows": [
                _request_body(normal_signal),
                _request_body(fault_signal),
            ]
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["count"] == 2
    assert [item["predicted_class"] for item in result["predictions"]] == [
        "normal",
        "inner_race",
    ]


def test_application_fails_fast_when_artifact_is_missing(tmp_path):
    missing_artifact = tmp_path / "missing.joblib"

    with (
        pytest.raises(FileNotFoundError, match="Model artifact not found"),
        TestClient(create_app(missing_artifact)),
    ):
        pass
