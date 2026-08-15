import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


def _validate_probability_inputs(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    classes: list[str] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(y_true, (pd.Series, np.ndarray)):
        raise TypeError("True labels must be a Series or NumPy array")

    if not isinstance(probabilities, np.ndarray):
        raise TypeError("Probabilities must be a NumPy array")

    true_values = y_true.to_numpy() if isinstance(y_true, pd.Series) else y_true
    class_values = np.asarray(classes)

    if true_values.ndim != 1 or true_values.size == 0:
        raise ValueError("True labels must be a non-empty one-dimensional array")

    if probabilities.ndim != 2:
        raise ValueError("Probabilities must be a two-dimensional array")

    if probabilities.shape != (true_values.size, class_values.size):
        raise ValueError(
            "Probability shape must match the number of samples and classes"
        )

    if class_values.ndim != 1 or class_values.size < 2:
        raise ValueError("Classes must contain at least two labels")

    if len(set(class_values.tolist())) != class_values.size:
        raise ValueError("Classes must not contain duplicates")

    if pd.isna(true_values).any() or pd.isna(class_values).any():
        raise ValueError("Labels and classes must not contain missing values")

    unknown_labels = set(true_values.tolist()) - set(class_values.tolist())

    if unknown_labels:
        raise ValueError(
            f"True labels are missing from classes: {sorted(unknown_labels)}"
        )

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain missing or infinite values")

    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Probabilities must be between zero and one")

    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Probability rows must sum to one")

    return true_values, probabilities, class_values


def build_prediction_analysis_table(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    classes: list[str] | np.ndarray,
    window_ids: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    """Build one confidence, margin, and entropy row per prediction."""
    true_values, probability_values, class_values = _validate_probability_inputs(
        y_true,
        probabilities,
        classes,
    )

    if window_ids is None:
        id_values = np.arange(true_values.size).astype(str)
    else:
        id_values = (
            window_ids.to_numpy() if isinstance(window_ids, pd.Series) else window_ids
        )

        if not isinstance(id_values, np.ndarray) or id_values.ndim != 1:
            raise TypeError("Window IDs must be a one-dimensional Series or array")

        if id_values.size != true_values.size:
            raise ValueError("Window ID count must match the label count")

        if pd.isna(id_values).any() or len(set(id_values.tolist())) != id_values.size:
            raise ValueError("Window IDs must be unique and non-missing")

    sorted_probabilities = np.sort(probability_values, axis=1)
    predicted_indices = np.argmax(probability_values, axis=1)
    predicted_labels = class_values[predicted_indices]
    confidence = sorted_probabilities[:, -1]
    margin = confidence - sorted_probabilities[:, -2]
    safe_probabilities = np.clip(probability_values, 1e-15, 1.0)
    normalized_entropy = -np.sum(
        safe_probabilities * np.log(safe_probabilities), axis=1
    ) / np.log(class_values.size)

    return pd.DataFrame(
        {
            "window_id": id_values,
            "true_label": true_values,
            "predicted_label": predicted_labels,
            "correct": predicted_labels == true_values,
            "confidence": confidence,
            "margin": margin,
            "normalized_entropy": normalized_entropy,
        }
    )


def build_calibration_table(
    prediction_table: pd.DataFrame,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Summarize top-label calibration in equal-width confidence bins."""
    required_columns = {"correct", "confidence"}

    if not isinstance(prediction_table, pd.DataFrame):
        raise TypeError("Prediction table must be a DataFrame")

    missing_columns = required_columns - set(prediction_table.columns)

    if missing_columns:
        raise ValueError(
            f"Prediction table is missing columns: {sorted(missing_columns)}"
        )

    if prediction_table.empty:
        raise ValueError("Prediction table must not be empty")

    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 2:
        raise ValueError("n_bins must be an integer of at least two")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.minimum(
        np.digitize(prediction_table["confidence"], bin_edges[1:-1]),
        n_bins - 1,
    )
    rows = []

    for bin_index in range(n_bins):
        bin_mask = bin_indices == bin_index
        bin_table = prediction_table.loc[bin_mask]

        if bin_table.empty:
            mean_confidence = np.nan
            accuracy = np.nan
            gap = np.nan
        else:
            mean_confidence = float(bin_table["confidence"].mean())
            accuracy = float(bin_table["correct"].mean())
            gap = abs(accuracy - mean_confidence)

        rows.append(
            {
                "bin_lower": bin_edges[bin_index],
                "bin_upper": bin_edges[bin_index + 1],
                "count": len(bin_table),
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "calibration_gap": gap,
            }
        )

    return pd.DataFrame(rows)


def calculate_probability_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    classes: list[str] | np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Calculate discrimination and calibration metrics from class probabilities."""
    true_values, probability_values, class_values = _validate_probability_inputs(
        y_true,
        probabilities,
        classes,
    )
    prediction_table = build_prediction_analysis_table(
        true_values,
        probability_values,
        class_values,
    )
    calibration_table = build_calibration_table(prediction_table, n_bins=n_bins)
    non_empty_bins = calibration_table["count"] > 0
    expected_calibration_error = float(
        (
            calibration_table.loc[non_empty_bins, "count"]
            / len(prediction_table)
            * calibration_table.loc[non_empty_bins, "calibration_gap"]
        ).sum()
    )
    class_to_index = {
        class_label: class_index
        for class_index, class_label in enumerate(class_values.tolist())
    }
    one_hot_labels = np.zeros_like(probability_values)
    one_hot_labels[
        np.arange(true_values.size),
        [class_to_index[label] for label in true_values],
    ] = 1.0
    multiclass_brier = float(
        np.mean(np.sum((probability_values - one_hot_labels) ** 2, axis=1))
    )

    if class_values.size == 2:
        roc_auc = roc_auc_score(
            true_values == class_values[1],
            probability_values[:, 1],
        )
    else:
        roc_auc = roc_auc_score(
            true_values,
            probability_values,
            labels=class_values,
            average="macro",
            multi_class="ovr",
        )

    return {
        "log_loss": float(
            log_loss(true_values, probability_values, labels=class_values)
        ),
        "macro_roc_auc_ovr": float(roc_auc),
        "multiclass_brier": multiclass_brier,
        "expected_calibration_error": expected_calibration_error,
        "mean_confidence": float(prediction_table["confidence"].mean()),
    }


def build_confidence_summary_table(
    prediction_table: pd.DataFrame,
) -> pd.DataFrame:
    """Compare confidence statistics for all, correct, and incorrect predictions."""
    required_columns = {
        "correct",
        "confidence",
        "margin",
        "normalized_entropy",
    }
    missing_columns = required_columns - set(prediction_table.columns)

    if missing_columns:
        raise ValueError(
            f"Prediction table is missing columns: {sorted(missing_columns)}"
        )

    groups = {
        "all": np.ones(len(prediction_table), dtype=bool),
        "correct": prediction_table["correct"].to_numpy(dtype=bool),
        "incorrect": ~prediction_table["correct"].to_numpy(dtype=bool),
    }
    rows = []

    for group_name, group_mask in groups.items():
        group = prediction_table.loc[group_mask]
        rows.append(
            {
                "group": group_name,
                "count": len(group),
                "mean_confidence": float(group["confidence"].mean()),
                "mean_margin": float(group["margin"].mean()),
                "mean_normalized_entropy": float(group["normalized_entropy"].mean()),
            }
        )

    return pd.DataFrame(rows).set_index("group")


def build_error_table(prediction_table: pd.DataFrame) -> pd.DataFrame:
    """Return misclassifications ordered from most to least confident."""
    if "correct" not in prediction_table or "confidence" not in prediction_table:
        raise ValueError("Prediction table must contain correct and confidence columns")

    return (
        prediction_table.loc[~prediction_table["correct"]]
        .sort_values(["confidence", "margin"], ascending=False)
        .reset_index(drop=True)
        .copy()
    )
