from pathlib import Path

import pandas as pd

from src.evaluation.classification import (
    build_classification_report_table,
    build_confusion_matrix_table,
    calculate_classification_metrics,
)
from src.models.baselines import (
    train_dummy_classifier,
    train_logistic_regression,
    train_random_forest,
)
from src.models.model_dataset import (
    MODEL_FEATURE_COLUMNS,
    prepare_model_splits,
)
from src.models.persistence import (
    save_model_artifact,
)
from src.pipelines.cwru_feature_pipeline import (
    build_cwru_feature_dataset,
)

SELECTED_MODEL_NAME = "logistic_regression"

DEFAULT_LOAD_TO_SPLIT = {
    0: "train",
    1: "train",
    2: "validation",
    3: "test",
}


def run_cwru_model_pipeline(
    manifest_path: str | Path,
    data_dir: str | Path,
    artifact_path: str | Path,
    window_size: int = 2048,
    stride: int = 1024,
    sampling_rate_hz: int = 12000,
) -> dict[str, object]:
    """
    Train, evaluate, and save the final CWRU classifier.
    """
    feature_table, metadata = build_cwru_feature_dataset(
        manifest_path=manifest_path,
        data_dir=data_dir,
        window_size=window_size,
        stride=stride,
        load_to_split=DEFAULT_LOAD_TO_SPLIT,
    )

    observed_sampling_rates = set(metadata["sampling_rate_hz"].unique().tolist())

    if observed_sampling_rates != {sampling_rate_hz}:
        raise ValueError(
            f"Expected sampling rate "
            f"{sampling_rate_hz}, got "
            f"{sorted(observed_sampling_rates)}"
        )

    model_splits = prepare_model_splits(
        feature_table,
        metadata,
    )

    X_train, y_train = model_splits["train"]

    X_validation, y_validation = model_splits["validation"]

    X_test, y_test = model_splits["test"]

    baseline_models = {
        "dummy": train_dummy_classifier(
            X_train,
            y_train,
        ),
        "logistic_regression": (
            train_logistic_regression(
                X_train,
                y_train,
            )
        ),
        "random_forest": train_random_forest(
            X_train,
            y_train,
        ),
    }

    validation_metrics = {}

    for model_name, model in baseline_models.items():
        validation_predictions = model.predict(X_validation)

        validation_metrics[model_name] = calculate_classification_metrics(
            y_validation,
            validation_predictions,
        )

    validation_metrics_table = pd.DataFrame.from_dict(
        validation_metrics,
        orient="index",
    )

    validation_metrics_table.index.name = "model"

    X_final_train = pd.concat(
        [
            X_train,
            X_validation,
        ],
        ignore_index=True,
    )

    y_final_train = pd.concat(
        [
            y_train,
            y_validation,
        ],
        ignore_index=True,
    )

    final_model = train_logistic_regression(
        X_final_train,
        y_final_train,
    )

    test_predictions = final_model.predict(X_test)

    test_metrics = calculate_classification_metrics(
        y_test,
        test_predictions,
    )

    test_confusion_matrix = build_confusion_matrix_table(
        y_test,
        test_predictions,
    )

    test_classification_report = build_classification_report_table(
        y_test,
        test_predictions,
    )

    saved_artifact_path = save_model_artifact(
        model=final_model,
        artifact_path=artifact_path,
        model_name=SELECTED_MODEL_NAME,
        feature_columns=(MODEL_FEATURE_COLUMNS),
        window_size=window_size,
        stride=stride,
        sampling_rate_hz=(sampling_rate_hz),
    )

    return {
        "validation_metrics": (validation_metrics_table),
        "test_metrics": test_metrics,
        "test_confusion_matrix": (test_confusion_matrix),
        "test_classification_report": (test_classification_report),
        "artifact_path": saved_artifact_path,
    }


if __name__ == "__main__":
    results = run_cwru_model_pipeline(
        manifest_path=("data/metadata/cwru_manifest.csv"),
        data_dir="data/raw/cwru",
        artifact_path=("artifacts/models/cwru_logistic_regression.joblib"),
    )

    print("Validation metrics:")
    print(results["validation_metrics"].round(6).to_string())

    print("\nFinal test metrics:")

    for metric_name, metric_value in results["test_metrics"].items():
        print(f"{metric_name}: {metric_value:.6f}")

    print("\nTest confusion matrix:")
    print(results["test_confusion_matrix"].to_string())

    print("\nTest classification report:")
    print(results["test_classification_report"].round(6).to_string())

    print(f"\nSaved model artifact: {results['artifact_path']}")
