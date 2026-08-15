import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.model_interpretation import (
    build_logistic_coefficient_table,
    build_mlp_input_weight_summary,
)
from src.datasets.cwru_dataset import build_cwru_window_dataset
from src.datasets.splitting import assign_load_based_splits
from src.evaluation.classification import (
    build_classification_report_table,
    build_confusion_matrix_table,
    calculate_classification_metrics,
)
from src.evaluation.probability import (
    build_calibration_table,
    build_confidence_summary_table,
    build_error_table,
    build_prediction_analysis_table,
    calculate_probability_metrics,
)
from src.features.feature_table import build_feature_table
from src.models.baselines import train_logistic_regression
from src.models.deep_learning import count_mlp_parameters, train_raw_signal_mlp
from src.models.model_dataset import MODEL_FEATURE_COLUMNS, prepare_model_splits
from src.models.persistence import (
    save_model_artifact,
    save_raw_signal_model_artifact,
)
from src.models.raw_signal_dataset import prepare_raw_signal_splits

DEFAULT_LOAD_TO_SPLIT = {
    0: "train",
    1: "train",
    2: "validation",
    3: "test",
}


def _evaluate_model(
    model: object,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series,
    window_ids: pd.Series,
) -> dict[str, object]:
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    classes = model.classes_
    prediction_table = build_prediction_analysis_table(
        y,
        probabilities,
        classes,
        window_ids=window_ids,
    )

    return {
        "metrics": {
            **calculate_classification_metrics(y, predictions),
            **calculate_probability_metrics(y, probabilities, classes),
        },
        "confusion_matrix": build_confusion_matrix_table(y, predictions),
        "classification_report": build_classification_report_table(y, predictions),
        "prediction_analysis": prediction_table,
        "calibration": build_calibration_table(prediction_table),
        "confidence_summary": build_confidence_summary_table(prediction_table),
        "errors": build_error_table(prediction_table),
    }


def _select_model(validation_metrics: pd.DataFrame) -> str:
    """Select by macro-F1, then balanced accuracy, preferring simpler ML on ties."""
    preference = {
        "logistic_regression_features": 1,
        "raw_signal_mlp": 0,
    }

    return max(
        validation_metrics.index,
        key=lambda model_name: (
            validation_metrics.loc[model_name, "macro_f1"],
            validation_metrics.loc[model_name, "balanced_accuracy"],
            preference[model_name],
        ),
    )


def _write_report_bundle(
    report_dir: Path,
    results: dict[str, object],
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    results["validation_metrics"].to_csv(report_dir / "validation_metrics.csv")
    results["test_metrics"].to_csv(report_dir / "test_metrics.csv")
    results["logistic_coefficients"].to_csv(
        report_dir / "logistic_coefficients.csv", index=False
    )
    results["mlp_input_weights"].to_csv(
        report_dir / "mlp_input_weight_segments.csv", index=False
    )

    for model_name, evaluation in results["test_evaluations"].items():
        evaluation["confusion_matrix"].to_csv(
            report_dir / f"{model_name}_confusion_matrix.csv"
        )
        evaluation["classification_report"].to_csv(
            report_dir / f"{model_name}_classification_report.csv"
        )
        evaluation["prediction_analysis"].to_csv(
            report_dir / f"{model_name}_predictions.csv", index=False
        )
        evaluation["calibration"].to_csv(
            report_dir / f"{model_name}_calibration.csv", index=False
        )
        evaluation["confidence_summary"].to_csv(
            report_dir / f"{model_name}_confidence_summary.csv"
        )
        evaluation["errors"].to_csv(
            report_dir / f"{model_name}_errors.csv", index=False
        )

    summary = {
        "selected_model": results["selected_model"],
        "validation_metrics": json.loads(
            results["validation_metrics"].to_json(orient="index")
        ),
        "test_metrics": json.loads(results["test_metrics"].to_json(orient="index")),
        "model_parameter_counts": results["model_parameter_counts"],
        "artifact_paths": {
            name: str(path) for name, path in results["artifact_paths"].items()
        },
    }
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def run_cwru_v1_5_pipeline(
    manifest_path: str | Path,
    data_dir: str | Path,
    feature_artifact_path: str | Path,
    raw_signal_artifact_path: str | Path,
    report_dir: str | Path | None = None,
    window_size: int = 2048,
    stride: int = 1024,
    sampling_rate_hz: int = 12000,
    mlp_hidden_layer_sizes: tuple[int, ...] = (64, 32, 16),
    mlp_max_iter: int = 80,
) -> dict[str, object]:
    """Run the complete V1.5 ML-versus-DL experiment and detailed evaluation."""
    windows, metadata = build_cwru_window_dataset(
        manifest_path=manifest_path,
        data_dir=data_dir,
        window_size=window_size,
        stride=stride,
    )
    split_metadata = assign_load_based_splits(metadata, DEFAULT_LOAD_TO_SPLIT)
    observed_sampling_rates = set(split_metadata["sampling_rate_hz"].unique().tolist())

    if observed_sampling_rates != {sampling_rate_hz}:
        raise ValueError(
            f"Expected sampling rate {sampling_rate_hz}, "
            f"got {sorted(observed_sampling_rates)}"
        )

    feature_table = build_feature_table(windows, split_metadata)
    feature_splits = prepare_model_splits(feature_table, split_metadata)
    raw_signal_splits = prepare_raw_signal_splits(windows, split_metadata)

    X_train_features, y_train = feature_splits["train"]
    X_validation_features, y_validation = feature_splits["validation"]
    X_test_features, y_test = feature_splits["test"]
    X_train_raw, y_train_raw = raw_signal_splits["train"]
    X_validation_raw, y_validation_raw = raw_signal_splits["validation"]
    X_test_raw, y_test_raw = raw_signal_splits["test"]

    validation_models = {
        "logistic_regression_features": train_logistic_regression(
            X_train_features, y_train
        ),
        "raw_signal_mlp": train_raw_signal_mlp(
            X_train_raw,
            y_train_raw,
            hidden_layer_sizes=mlp_hidden_layer_sizes,
            max_iter=mlp_max_iter,
        ),
    }
    validation_ids = split_metadata.loc[
        split_metadata["split"].eq("validation"), "window_id"
    ].reset_index(drop=True)
    validation_inputs = {
        "logistic_regression_features": X_validation_features,
        "raw_signal_mlp": X_validation_raw,
    }
    validation_labels = {
        "logistic_regression_features": y_validation,
        "raw_signal_mlp": y_validation_raw,
    }
    validation_evaluations = {
        model_name: _evaluate_model(
            model,
            validation_inputs[model_name],
            validation_labels[model_name],
            validation_ids,
        )
        for model_name, model in validation_models.items()
    }
    validation_metrics = pd.DataFrame.from_dict(
        {
            model_name: evaluation["metrics"]
            for model_name, evaluation in validation_evaluations.items()
        },
        orient="index",
    )
    validation_metrics.index.name = "model"
    selected_model = _select_model(validation_metrics)

    X_final_features = pd.concat(
        [X_train_features, X_validation_features], ignore_index=True
    )
    y_final = pd.concat([y_train, y_validation], ignore_index=True)
    X_final_raw = np.concatenate([X_train_raw, X_validation_raw], axis=0)
    y_final_raw = pd.concat([y_train_raw, y_validation_raw], ignore_index=True)

    final_models = {
        "logistic_regression_features": train_logistic_regression(
            X_final_features, y_final
        ),
        "raw_signal_mlp": train_raw_signal_mlp(
            X_final_raw,
            y_final_raw,
            hidden_layer_sizes=mlp_hidden_layer_sizes,
            max_iter=mlp_max_iter,
        ),
    }
    test_ids = split_metadata.loc[
        split_metadata["split"].eq("test"), "window_id"
    ].reset_index(drop=True)
    test_inputs = {
        "logistic_regression_features": X_test_features,
        "raw_signal_mlp": X_test_raw,
    }
    test_labels = {
        "logistic_regression_features": y_test,
        "raw_signal_mlp": y_test_raw,
    }
    test_evaluations = {
        model_name: _evaluate_model(
            model,
            test_inputs[model_name],
            test_labels[model_name],
            test_ids,
        )
        for model_name, model in final_models.items()
    }
    test_metrics = pd.DataFrame.from_dict(
        {
            model_name: evaluation["metrics"]
            for model_name, evaluation in test_evaluations.items()
        },
        orient="index",
    )
    test_metrics.index.name = "model"

    logistic_coefficients = build_logistic_coefficient_table(
        final_models["logistic_regression_features"], MODEL_FEATURE_COLUMNS
    )
    mlp_input_weights = build_mlp_input_weight_summary(
        final_models["raw_signal_mlp"],
        window_size=window_size,
        sampling_rate_hz=sampling_rate_hz,
    )
    mlp_parameter_count = count_mlp_parameters(final_models["raw_signal_mlp"])
    logistic_classifier = final_models["logistic_regression_features"].named_steps[
        "classifier"
    ]
    logistic_parameter_count = int(
        logistic_classifier.coef_.size + logistic_classifier.intercept_.size
    )

    feature_artifact = save_model_artifact(
        model=final_models["logistic_regression_features"],
        artifact_path=feature_artifact_path,
        model_name="logistic_regression",
        feature_columns=MODEL_FEATURE_COLUMNS,
        window_size=window_size,
        stride=stride,
        sampling_rate_hz=sampling_rate_hz,
    )
    raw_signal_artifact = save_raw_signal_model_artifact(
        model=final_models["raw_signal_mlp"],
        artifact_path=raw_signal_artifact_path,
        model_name="raw_signal_mlp",
        window_size=window_size,
        stride=stride,
        sampling_rate_hz=sampling_rate_hz,
        training_config={
            "hidden_layer_sizes": list(mlp_hidden_layer_sizes),
            "max_iter": mlp_max_iter,
            "random_state": 42,
            "class_weighting": "balanced_sample_weight",
            "early_stopping": True,
        },
    )

    results = {
        "selected_model": selected_model,
        "validation_metrics": validation_metrics,
        "validation_evaluations": validation_evaluations,
        "test_metrics": test_metrics,
        "test_evaluations": test_evaluations,
        "logistic_coefficients": logistic_coefficients,
        "mlp_input_weights": mlp_input_weights,
        "model_parameter_counts": {
            "logistic_regression_features": logistic_parameter_count,
            "raw_signal_mlp": mlp_parameter_count,
        },
        "artifact_paths": {
            "logistic_regression_features": feature_artifact,
            "raw_signal_mlp": raw_signal_artifact,
        },
    }

    if report_dir is not None:
        _write_report_bundle(Path(report_dir), results)

    return results


if __name__ == "__main__":
    pipeline_results = run_cwru_v1_5_pipeline(
        manifest_path="data/metadata/cwru_manifest.csv",
        data_dir="data/raw/cwru",
        feature_artifact_path="artifacts/models/cwru_logistic_regression.joblib",
        raw_signal_artifact_path="artifacts/models/cwru_raw_signal_mlp.joblib",
        report_dir="outputs/reports/v1_5",
    )

    print("Validation comparison:")
    print(pipeline_results["validation_metrics"].round(6).to_string())
    print(f"\nSelected model: {pipeline_results['selected_model']}")
    print("\nHeld-out test comparison:")
    print(pipeline_results["test_metrics"].round(6).to_string())
    print("\nParameter counts:")

    for name, count in pipeline_results["model_parameter_counts"].items():
        print(f"{name}: {count}")

    print("\nSaved artifacts:")

    for name, path in pipeline_results["artifact_paths"].items():
        print(f"{name}: {path}")
