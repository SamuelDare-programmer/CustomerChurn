"""Reusable evaluation utilities for the Telco customer churn project."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_monthly_revenue_exposure(
    churn_probabilities: pd.Series | np.ndarray,
    monthly_charges: pd.Series | np.ndarray,
) -> float:
    """Return probability-weighted monthly revenue exposure, not guaranteed loss."""
    probabilities = np.asarray(churn_probabilities, dtype=float)
    charges = np.asarray(monthly_charges, dtype=float)
    if probabilities.shape != charges.shape:
        raise ValueError("Probabilities and monthly charges must have the same shape.")
    if not np.isfinite(probabilities).all() or not np.isfinite(charges).all():
        raise ValueError("Inputs must contain only finite values.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Churn probabilities must be between 0 and 1.")
    if (charges < 0).any():
        raise ValueError("Monthly charges cannot be negative.")
    return float(np.dot(probabilities, charges))


def threshold_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: pd.Series | np.ndarray,
    thresholds: np.ndarray | list[float],
    false_negative_cost: float | None = None,
    false_positive_cost: float | None = None,
) -> pd.DataFrame:
    """Compare classification trade-offs; optionally calculate supplied error costs."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    if y_true.shape != probabilities.shape:
        raise ValueError("Targets and probabilities must have the same shape.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Targets must be binary (0/1).")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be finite and between 0 and 1.")
    if ((thresholds <= 0) | (thresholds >= 1)).any():
        raise ValueError("Thresholds must be strictly between 0 and 1.")
    if (false_negative_cost is None) != (false_positive_cost is None):
        raise ValueError("Provide both error costs or neither.")
    if false_negative_cost is not None and min(false_negative_cost, false_positive_cost) < 0:
        raise ValueError("Error costs cannot be negative.")

    rows = []
    for threshold in thresholds:
        predicted = (probabilities >= threshold).astype(int)
        false_negatives = int(((y_true == 1) & (predicted == 0)).sum())
        false_positives = int(((y_true == 0) & (predicted == 1)).sum())
        row = {
            "threshold": float(threshold),
            "precision": precision_score(y_true, predicted, zero_division=0),
            "recall": recall_score(y_true, predicted, zero_division=0),
            "flagged_customers": int(predicted.sum()),
            "false_positives": false_positives,
            "false_negatives": false_negatives,
        }
        if false_negative_cost is not None:
            row["estimated_error_cost"] = (
                false_negatives * false_negative_cost
                + false_positives * false_positive_cost
            )
        rows.append(row)
    return pd.DataFrame(rows)


def probability_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Summarise ranking and probability accuracy separately."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if y_true.shape != probabilities.shape:
        raise ValueError("Targets and probabilities must have the same shape.")
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
    }
