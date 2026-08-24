from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt

MAX_BATCH_SIZE = 32

PositiveStrictInt = Annotated[StrictInt, Field(gt=0)]


class SignalWindowRequest(BaseModel):
    """One raw vibration window and its acquisition sampling rate."""

    model_config = ConfigDict(extra="forbid")

    sampling_rate_hz: PositiveStrictInt
    signal: list[FiniteFloat] = Field(min_length=4)


class BatchPredictionRequest(BaseModel):
    """A bounded collection of independent vibration windows."""

    model_config = ConfigDict(extra="forbid")

    windows: list[SignalWindowRequest] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
    )


class PredictionResponse(BaseModel):
    """Class prediction and evaluated in-distribution probabilities."""

    predicted_class: str
    probabilities: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)
    model_name: str
    artifact_version: str
    warnings: list[str]


class BatchPredictionResponse(BaseModel):
    """Predictions returned in the same order as the request windows."""

    count: int = Field(ge=1)
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Readiness information for the loaded inference model."""

    status: str
    api_version: str
    model_name: str
    artifact_version: str


class ModelInfoResponse(BaseModel):
    """Public model metadata and the input contract enforced by the API."""

    api_version: str
    model_name: str
    artifact_version: str
    input_kind: str
    window_size: int = Field(gt=0)
    stride: int = Field(gt=0)
    sampling_rate_hz: int = Field(gt=0)
    feature_columns: list[str]
    classes: list[str]
    limitations: list[str]
