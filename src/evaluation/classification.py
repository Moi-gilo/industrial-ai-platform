import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def _validate_classification_labels(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate and convert classification labels.
    """
    valid_types = (
        pd.Series,
        np.ndarray,
    )

    if not isinstance(y_true, valid_types):
        raise TypeError("True labels must be a Series or NumPy array")

    if not isinstance(y_pred, valid_types):
        raise TypeError("Predicted labels must be a Series or NumPy array")

    true_values = y_true.to_numpy() if isinstance(y_true, pd.Series) else y_true

    predicted_values = y_pred.to_numpy() if isinstance(y_pred, pd.Series) else y_pred

    if true_values.ndim != 1:
        raise ValueError("True labels must be one-dimensional")

    if predicted_values.ndim != 1:
        raise ValueError("Predicted labels must be one-dimensional")

    if true_values.size == 0:
        raise ValueError("True labels must not be empty")

    if predicted_values.size == 0:
        raise ValueError("Predicted labels must not be empty")

    if true_values.shape[0] != predicted_values.shape[0]:
        raise ValueError(
            f"True and predicted label counts "
            f"do not match: "
            f"{true_values.shape[0]} != "
            f"{predicted_values.shape[0]}"
        )

    if pd.isna(true_values).any():
        raise ValueError("True labels contain missing values")

    if pd.isna(predicted_values).any():
        raise ValueError("Predicted labels contain missing values")

    return true_values, predicted_values


def _get_sorted_labels(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
) -> list[str]:
    """
    Collect and sort all true and predicted labels.
    """
    return sorted(set(true_values.tolist()) | set(predicted_values.tolist()))


def calculate_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> dict[str, float]:
    """
    Calculate basic multiclass classification metrics.
    """
    true_values, predicted_values = _validate_classification_labels(
        y_true,
        y_pred,
    )

    accuracy = float(
        accuracy_score(
            true_values,
            predicted_values,
        )
    )

    balanced_accuracy = float(
        balanced_accuracy_score(
            true_values,
            predicted_values,
        )
    )

    macro_f1 = float(
        f1_score(
            true_values,
            predicted_values,
            average="macro",
            zero_division=0,
        )
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
    }


def build_confusion_matrix_table(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """
    Build a labelled confusion matrix table.
    """
    true_values, predicted_values = _validate_classification_labels(
        y_true,
        y_pred,
    )

    labels = _get_sorted_labels(
        true_values,
        predicted_values,
    )

    matrix = confusion_matrix(
        true_values,
        predicted_values,
        labels=labels,
    )

    return pd.DataFrame(
        matrix,
        index=pd.Index(
            labels,
            name="actual",
        ),
        columns=pd.Index(
            labels,
            name="predicted",
        ),
    )


def build_classification_report_table(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """
    Build a per-class classification report table.
    """
    true_values, predicted_values = _validate_classification_labels(
        y_true,
        y_pred,
    )

    labels = _get_sorted_labels(
        true_values,
        predicted_values,
    )

    report = classification_report(
        true_values,
        predicted_values,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    report_table = pd.DataFrame(report).transpose()

    selected_rows = labels + [
        "macro avg",
        "weighted avg",
    ]

    selected_columns = [
        "precision",
        "recall",
        "f1-score",
        "support",
    ]

    return report_table.loc[
        selected_rows,
        selected_columns,
    ].copy()
