from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from src.features.feature_table import build_feature_table
from src.models.model_dataset import MODEL_FEATURE_COLUMNS
from src.models.persistence import load_model_artifact

CONFIDENCE_WARNING = (
    "Confidence is meaningful only for inputs similar to the controlled CWRU "
    "training distribution; it is not a guarantee of real-world reliability."
)

MODEL_LIMITATIONS = (
    "Trained on the controlled CWRU bearing dataset with artificial faults.",
    "Validated across motor loads, not across machines, sensors, or datasets.",
    "Supports only the four known training classes and does not detect unknown faults.",
    CONFIDENCE_WARNING,
)


class InferenceContractError(ValueError):
    """Raised when a request violates the saved model input contract."""


class ModelContractError(RuntimeError):
    """Raised when an artifact cannot safely support the V2.0 API contract."""


class ModelInferenceError(RuntimeError):
    """Raised when a contract-valid input cannot be scored by the model."""


@dataclass(frozen=True)
class PredictionResult:
    predicted_class: str
    probabilities: dict[str, float]
    confidence: float
    model_name: str
    artifact_version: str
    warnings: list[str]


class BearingFaultInferenceService:
    """Convert raw vibration windows into validated model predictions."""

    def __init__(self, artifact: dict[str, object]) -> None:
        self._artifact = artifact
        self._model = self._require_model(artifact.get("model"))
        self._model_name = self._require_non_empty_string(
            artifact.get("model_name"),
            "model_name",
        )
        self._artifact_version = self._require_non_empty_string(
            artifact.get("artifact_version"),
            "artifact_version",
        )
        self._window_size = self._require_positive_integer(
            artifact.get("window_size"),
            "window_size",
        )
        self._stride = self._require_positive_integer(
            artifact.get("stride"),
            "stride",
        )
        self._sampling_rate_hz = self._require_positive_integer(
            artifact.get("sampling_rate_hz"),
            "sampling_rate_hz",
        )
        self._feature_columns = self._require_string_list(
            artifact.get("feature_columns"),
            "feature_columns",
        )
        self._classes = self._require_string_list(
            artifact.get("classes"),
            "classes",
        )

        self._validate_model_contract()

    @classmethod
    def from_artifact_path(
        cls,
        artifact_path: str | Path,
    ) -> "BearingFaultInferenceService":
        """Load one trusted local artifact and validate its serving contract."""
        return cls(load_model_artifact(artifact_path))

    @staticmethod
    def _require_model(value: object) -> BaseEstimator:
        if not isinstance(value, BaseEstimator):
            raise ModelContractError("Artifact model must be a scikit-learn estimator")

        return value

    @staticmethod
    def _require_non_empty_string(value: object, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ModelContractError(
                f"Artifact field '{field_name}' must be a non-empty string"
            )

        return value

    @staticmethod
    def _require_positive_integer(value: object, field_name: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ModelContractError(
                f"Artifact field '{field_name}' must be a positive integer"
            )

        return value

    @staticmethod
    def _require_string_list(value: object, field_name: str) -> list[str]:
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(item, str) and item for item in value)
        ):
            raise ModelContractError(
                f"Artifact field '{field_name}' must be a non-empty string list"
            )

        if len(value) != len(set(value)):
            raise ModelContractError(
                f"Artifact field '{field_name}' must not contain duplicates"
            )

        return value.copy()

    def _validate_model_contract(self) -> None:
        if tuple(self._feature_columns) != MODEL_FEATURE_COLUMNS:
            raise ModelContractError(
                "Artifact feature columns do not match the V2.0 feature extractor"
            )

        if not hasattr(self._model, "feature_names_in_"):
            raise ModelContractError("Artifact model does not expose feature names")

        model_feature_columns = self._model.feature_names_in_.tolist()

        if model_feature_columns != self._feature_columns:
            raise ModelContractError(
                "Artifact feature order does not match the fitted model feature order"
            )

        if not hasattr(self._model, "classes_"):
            raise ModelContractError("Artifact model does not expose fitted classes")

        model_classes = self._model.classes_.tolist()

        if model_classes != self._classes:
            raise ModelContractError(
                "Artifact classes do not match the fitted model classes"
            )

        if not callable(getattr(self._model, "predict_proba", None)):
            raise ModelContractError(
                "Artifact model must support probability prediction"
            )

    @property
    def model_info(self) -> dict[str, Any]:
        return {
            "model_name": self._model_name,
            "artifact_version": self._artifact_version,
            "input_kind": "raw_vibration_window",
            "window_size": self._window_size,
            "stride": self._stride,
            "sampling_rate_hz": self._sampling_rate_hz,
            "feature_columns": self._feature_columns.copy(),
            "classes": self._classes.copy(),
            "limitations": list(MODEL_LIMITATIONS),
        }

    def predict(
        self,
        signal: list[float],
        sampling_rate_hz: int,
    ) -> PredictionResult:
        model_input = self._build_model_input(signal, sampling_rate_hz)

        try:
            predictions = np.asarray(self._model.predict(model_input))
            probability_rows = np.asarray(
                self._model.predict_proba(model_input),
                dtype=np.float64,
            )
        except Exception as error:
            raise ModelInferenceError("Model prediction failed") from error

        if predictions.shape != (1,):
            raise ModelInferenceError(
                f"Expected one prediction, got shape {predictions.shape}"
            )

        expected_probability_shape = (1, len(self._classes))

        if probability_rows.shape != expected_probability_shape:
            raise ModelInferenceError(
                "Probability output does not match the artifact class contract"
            )

        probability_values = probability_rows[0]

        if not np.isfinite(probability_values).all():
            raise ModelInferenceError("Model returned non-finite probabilities")

        if np.any(probability_values < 0.0) or np.any(probability_values > 1.0):
            raise ModelInferenceError("Model returned probabilities outside [0, 1]")

        if not np.isclose(float(probability_values.sum()), 1.0, atol=1e-6):
            raise ModelInferenceError("Model probabilities do not sum to one")

        predicted_class = str(predictions[0])
        maximum_probability_index = int(np.argmax(probability_values))
        maximum_probability_class = self._classes[maximum_probability_index]

        if predicted_class != maximum_probability_class:
            raise ModelInferenceError(
                "Predicted class does not match the maximum model probability"
            )

        probabilities = {
            class_name: float(probability)
            for class_name, probability in zip(
                self._classes,
                probability_values,
                strict=True,
            )
        }

        return PredictionResult(
            predicted_class=predicted_class,
            probabilities=probabilities,
            confidence=float(probability_values[maximum_probability_index]),
            model_name=self._model_name,
            artifact_version=self._artifact_version,
            warnings=[CONFIDENCE_WARNING],
        )

    def _build_model_input(
        self,
        signal: list[float],
        sampling_rate_hz: int,
    ) -> pd.DataFrame:
        if (
            not isinstance(sampling_rate_hz, int)
            or isinstance(sampling_rate_hz, bool)
            or sampling_rate_hz <= 0
        ):
            raise InferenceContractError("sampling_rate_hz must be a positive integer")

        if sampling_rate_hz != self._sampling_rate_hz:
            raise InferenceContractError(
                f"Expected sampling_rate_hz {self._sampling_rate_hz}, "
                f"got {sampling_rate_hz}"
            )

        try:
            numeric_signal = np.asarray(signal, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise InferenceContractError(
                "Signal must contain numeric values"
            ) from error

        if numeric_signal.ndim != 1:
            raise InferenceContractError("Signal must be one-dimensional")

        if numeric_signal.size != self._window_size:
            raise InferenceContractError(
                f"Expected signal length {self._window_size}, got {numeric_signal.size}"
            )

        if not np.isfinite(numeric_signal).all():
            raise InferenceContractError("Signal must contain only finite values")

        metadata = pd.DataFrame(
            {
                "window_id": ["request-window-0"],
                "sampling_rate_hz": [sampling_rate_hz],
            }
        )

        try:
            feature_table = build_feature_table(
                windows=numeric_signal.reshape(1, -1),
                metadata=metadata,
            )
        except (TypeError, ValueError) as error:
            raise InferenceContractError(str(error)) from error

        return feature_table.loc[:, self._feature_columns]
