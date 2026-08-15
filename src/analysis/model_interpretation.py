import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


def build_logistic_coefficient_table(
    model: Pipeline,
    feature_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Build a ranked, class-specific table of scaled logistic coefficients."""
    if not isinstance(model, Pipeline):
        raise TypeError("Model must be a scikit-learn Pipeline")

    classifier = model.named_steps.get("classifier")

    if not isinstance(classifier, LogisticRegression):
        raise TypeError("Pipeline classifier must be LogisticRegression")

    if not hasattr(classifier, "coef_"):
        raise ValueError("Logistic Regression model must be fitted")

    if classifier.coef_.shape[1] != len(feature_columns):
        raise ValueError("Feature columns do not match fitted coefficient count")

    rows = []

    for class_label, coefficients in zip(classifier.classes_, classifier.coef_):
        for feature_name, coefficient in zip(feature_columns, coefficients):
            rows.append(
                {
                    "class": class_label,
                    "feature": feature_name,
                    "coefficient": float(coefficient),
                    "absolute_coefficient": abs(float(coefficient)),
                    "direction": "positive" if coefficient >= 0 else "negative",
                }
            )

    table = pd.DataFrame(rows)
    table["rank_within_class"] = (
        table.groupby("class")["absolute_coefficient"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    return table.sort_values(["class", "rank_within_class"], ignore_index=True)


def build_mlp_input_weight_summary(
    model: Pipeline,
    window_size: int,
    sampling_rate_hz: int,
    segment_count: int = 16,
) -> pd.DataFrame:
    """Aggregate first-layer absolute MLP weights across signal-time segments."""
    if not isinstance(model, Pipeline):
        raise TypeError("Model must be a scikit-learn Pipeline")

    classifier = model.named_steps.get("classifier")

    if not isinstance(classifier, MLPClassifier):
        raise TypeError("Pipeline classifier must be an MLPClassifier")

    if not hasattr(classifier, "coefs_"):
        raise ValueError("MLP model must be fitted")

    if classifier.coefs_[0].shape[0] != window_size:
        raise ValueError("Window size does not match the MLP input layer")

    if sampling_rate_hz <= 0:
        raise ValueError("Sampling rate must be positive")

    if not isinstance(segment_count, int) or not 2 <= segment_count <= window_size:
        raise ValueError("Segment count must be between two and the window size")

    input_importance = np.mean(np.abs(classifier.coefs_[0]), axis=1)
    segments = np.array_split(np.arange(window_size), segment_count)
    rows = []

    for segment_index, sample_indices in enumerate(segments):
        start_sample = int(sample_indices[0])
        end_sample = int(sample_indices[-1] + 1)
        rows.append(
            {
                "segment": segment_index,
                "start_sample": start_sample,
                "end_sample": end_sample,
                "start_time_ms": start_sample / sampling_rate_hz * 1000.0,
                "end_time_ms": end_sample / sampling_rate_hz * 1000.0,
                "mean_absolute_input_weight": float(
                    input_importance[sample_indices].mean()
                ),
            }
        )

    table = pd.DataFrame(rows)
    total_importance = table["mean_absolute_input_weight"].sum()
    table["importance_share"] = table["mean_absolute_input_weight"] / total_importance
    table["rank"] = (
        table["mean_absolute_input_weight"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    return table.sort_values("segment", ignore_index=True)
