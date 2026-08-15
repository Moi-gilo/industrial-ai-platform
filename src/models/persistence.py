from pathlib import Path

import joblib
from sklearn.base import BaseEstimator

MODEL_ARTIFACT_VERSION = "1.0"
RAW_SIGNAL_ARTIFACT_VERSION = "1.5"


def save_model_artifact(
    model: BaseEstimator,
    artifact_path: str | Path,
    model_name: str,
    feature_columns: tuple[str, ...],
    window_size: int,
    stride: int,
    sampling_rate_hz: int,
) -> Path:
    """
    Save a fitted model and its preprocessing metadata.
    """
    path = Path(artifact_path)

    if path.suffix.lower() != ".joblib":
        raise ValueError(f"Model artifact must use .joblib: {path}")

    if not isinstance(model, BaseEstimator):
        raise TypeError("Model must be a scikit-learn estimator")

    if not hasattr(model, "classes_"):
        raise ValueError("Model must be fitted before saving")

    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Model does not contain feature names")

    if not model_name.strip():
        raise ValueError("Model name must not be empty")

    if not feature_columns:
        raise ValueError("Feature columns must not be empty")

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Feature columns must not contain duplicates")

    model_feature_columns = model.feature_names_in_.tolist()

    if model_feature_columns != list(feature_columns):
        raise ValueError(
            "Artifact feature columns do not match the fitted model feature order"
        )

    integer_parameters = {
        "window_size": window_size,
        "stride": stride,
        "sampling_rate_hz": sampling_rate_hz,
    }

    for parameter_name, parameter_value in integer_parameters.items():
        if (
            not isinstance(parameter_value, int)
            or isinstance(parameter_value, bool)
            or parameter_value <= 0
        ):
            raise ValueError(f"{parameter_name} must be a positive integer")

    artifact = {
        "artifact_version": MODEL_ARTIFACT_VERSION,
        "model_name": model_name,
        "model": model,
        "feature_columns": list(feature_columns),
        "window_size": window_size,
        "stride": stride,
        "sampling_rate_hz": sampling_rate_hz,
        "classes": model.classes_.tolist(),
    }

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        artifact,
        path,
        compress=3,
    )

    return path


def load_model_artifact(
    artifact_path: str | Path,
) -> dict[str, object]:
    """
    Load and validate a saved model artifact.
    """
    path = Path(artifact_path)

    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    if path.suffix.lower() != ".joblib":
        raise ValueError(f"Model artifact must use .joblib: {path}")

    artifact = joblib.load(path)

    if not isinstance(artifact, dict):
        raise TypeError("Model artifact must contain a dictionary")

    required_keys = {
        "artifact_version",
        "model_name",
        "model",
        "feature_columns",
        "window_size",
        "stride",
        "sampling_rate_hz",
        "classes",
    }

    missing_keys = required_keys - set(artifact)

    if missing_keys:
        raise ValueError(f"Model artifact is missing keys: {sorted(missing_keys)}")

    if artifact["artifact_version"] != MODEL_ARTIFACT_VERSION:
        raise ValueError(
            f"Unsupported model artifact version: {artifact['artifact_version']}"
        )

    if not isinstance(
        artifact["model"],
        BaseEstimator,
    ):
        raise TypeError("Artifact model must be a scikit-learn estimator")

    return artifact


def save_raw_signal_model_artifact(
    model: BaseEstimator,
    artifact_path: str | Path,
    model_name: str,
    window_size: int,
    stride: int,
    sampling_rate_hz: int,
    training_config: dict[str, object],
) -> Path:
    """Save a fitted raw-signal model and its inference contract."""
    path = Path(artifact_path)

    if path.suffix.lower() != ".joblib":
        raise ValueError(f"Model artifact must use .joblib: {path}")

    if not isinstance(model, BaseEstimator):
        raise TypeError("Model must be a scikit-learn estimator")

    if not hasattr(model, "classes_"):
        raise ValueError("Model must be fitted before saving")

    if not model_name.strip():
        raise ValueError("Model name must not be empty")

    integer_parameters = {
        "window_size": window_size,
        "stride": stride,
        "sampling_rate_hz": sampling_rate_hz,
    }

    for parameter_name, parameter_value in integer_parameters.items():
        if (
            not isinstance(parameter_value, int)
            or isinstance(parameter_value, bool)
            or parameter_value <= 0
        ):
            raise ValueError(f"{parameter_name} must be a positive integer")

    if not isinstance(training_config, dict) or not training_config:
        raise ValueError("Training config must be a non-empty dictionary")

    artifact = {
        "artifact_version": RAW_SIGNAL_ARTIFACT_VERSION,
        "model_name": model_name,
        "model_family": "raw_signal_mlp",
        "input_kind": "raw_signal_window",
        "input_shape": [window_size],
        "model": model,
        "window_size": window_size,
        "stride": stride,
        "sampling_rate_hz": sampling_rate_hz,
        "classes": model.classes_.tolist(),
        "training_config": training_config.copy(),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)

    return path


def load_raw_signal_model_artifact(
    artifact_path: str | Path,
) -> dict[str, object]:
    """Load and validate a V1.5 raw-signal model artifact."""
    path = Path(artifact_path)

    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    if path.suffix.lower() != ".joblib":
        raise ValueError(f"Model artifact must use .joblib: {path}")

    artifact = joblib.load(path)

    if not isinstance(artifact, dict):
        raise TypeError("Model artifact must contain a dictionary")

    required_keys = {
        "artifact_version",
        "model_name",
        "model_family",
        "input_kind",
        "input_shape",
        "model",
        "window_size",
        "stride",
        "sampling_rate_hz",
        "classes",
        "training_config",
    }
    missing_keys = required_keys - set(artifact)

    if missing_keys:
        raise ValueError(f"Model artifact is missing keys: {sorted(missing_keys)}")

    if artifact["artifact_version"] != RAW_SIGNAL_ARTIFACT_VERSION:
        raise ValueError(
            f"Unsupported raw-signal artifact version: {artifact['artifact_version']}"
        )

    if artifact["input_kind"] != "raw_signal_window":
        raise ValueError(f"Unsupported input kind: {artifact['input_kind']}")

    if not isinstance(artifact["model"], BaseEstimator):
        raise TypeError("Artifact model must be a scikit-learn estimator")

    if artifact["input_shape"] != [artifact["window_size"]]:
        raise ValueError("Artifact input shape does not match its window size")

    return artifact
