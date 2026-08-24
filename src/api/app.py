import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    SignalWindowRequest,
)
from src.api.service import (
    BearingFaultInferenceService,
    InferenceContractError,
    ModelInferenceError,
)

API_VERSION = "2.0.0"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_PATH = (
    PROJECT_ROOT / "artifacts" / "models" / "cwru_logistic_regression.joblib"
)
MODEL_ARTIFACT_ENVIRONMENT_VARIABLE = "CWRU_MODEL_ARTIFACT"


def _resolve_artifact_path(artifact_path: str | Path | None) -> Path:
    if artifact_path is not None:
        return Path(artifact_path)

    environment_path = os.getenv(MODEL_ARTIFACT_ENVIRONMENT_VARIABLE)

    if environment_path:
        return Path(environment_path)

    return DEFAULT_ARTIFACT_PATH


def create_app(artifact_path: str | Path | None = None) -> FastAPI:
    """Create an API that loads one trusted model artifact at startup."""
    resolved_artifact_path = _resolve_artifact_path(artifact_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.inference_service = (
            BearingFaultInferenceService.from_artifact_path(resolved_artifact_path)
        )
        yield

    application = FastAPI(
        title="Industrial Bearing Fault Diagnosis API",
        summary="V2.0 online inference for one validated vibration window.",
        description=(
            "The service applies the exact V1.5 feature extractor and selected "
            "Logistic Regression pipeline. Predictions are valid only for inputs "
            "compatible with the saved CWRU model contract."
        ),
        version=API_VERSION,
        lifespan=lifespan,
    )

    @application.exception_handler(InferenceContractError)
    async def handle_inference_contract_error(
        request: Request,
        error: InferenceContractError,
    ) -> JSONResponse:
        del request
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @application.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        del request
        sanitized_errors = [
            {
                key: value
                for key, value in validation_error.items()
                if key not in {"input", "url"}
            }
            for validation_error in error.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": sanitized_errors},
        )

    @application.exception_handler(ModelInferenceError)
    async def handle_model_inference_error(
        request: Request,
        error: ModelInferenceError,
    ) -> JSONResponse:
        del request, error
        return JSONResponse(
            status_code=500,
            content={"detail": "Model inference failed"},
        )

    def get_service(request: Request) -> BearingFaultInferenceService:
        return request.app.state.inference_service

    @application.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "name": "Industrial Bearing Fault Diagnosis API",
            "version": API_VERSION,
            "documentation": "/docs",
        }

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        service = get_service(request)
        model_info = service.model_info
        return HealthResponse(
            status="ready",
            api_version=API_VERSION,
            model_name=model_info["model_name"],
            artifact_version=model_info["artifact_version"],
        )

    @application.get("/model-info", response_model=ModelInfoResponse)
    def model_info(request: Request) -> ModelInfoResponse:
        service = get_service(request)
        return ModelInfoResponse(
            api_version=API_VERSION,
            **service.model_info,
        )

    @application.post("/predict", response_model=PredictionResponse)
    def predict(
        prediction_request: SignalWindowRequest,
        request: Request,
    ) -> PredictionResponse:
        service = get_service(request)
        prediction = service.predict(
            signal=prediction_request.signal,
            sampling_rate_hz=prediction_request.sampling_rate_hz,
        )
        return PredictionResponse(**prediction.__dict__)

    @application.post("/predict/batch", response_model=BatchPredictionResponse)
    def predict_batch(
        prediction_request: BatchPredictionRequest,
        request: Request,
    ) -> BatchPredictionResponse:
        service = get_service(request)
        predictions = [
            PredictionResponse(
                **service.predict(
                    signal=window.signal,
                    sampling_rate_hz=window.sampling_rate_hz,
                ).__dict__
            )
            for window in prediction_request.windows
        ]
        return BatchPredictionResponse(
            count=len(predictions),
            predictions=predictions,
        )

    return application


app = create_app()
