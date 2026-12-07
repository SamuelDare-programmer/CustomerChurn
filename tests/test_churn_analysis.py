import numpy as np
import pandas as pd
import pytest

from src.churn_analysis import (
    expected_monthly_revenue_exposure,
    probability_metrics,
    threshold_metrics,
)


def test_expected_monthly_revenue_exposure_is_probability_weighted():
    assert expected_monthly_revenue_exposure([0.5, 0.25], [100, 80]) == pytest.approx(70)


def test_expected_monthly_revenue_exposure_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        expected_monthly_revenue_exposure([1.2], [50])


def test_expected_monthly_revenue_exposure_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        expected_monthly_revenue_exposure([0.2, 0.8], [50])


def test_threshold_metrics_reports_tradeoffs():
    result = threshold_metrics(
        y_true=[0, 0, 1, 1],
        probabilities=[0.1, 0.7, 0.4, 0.9],
        thresholds=[0.5],
    )
    assert result.loc[0, "flagged_customers"] == 2
    assert result.loc[0, "false_positives"] == 1
    assert result.loc[0, "false_negatives"] == 1


def test_threshold_metrics_cost_requires_both_costs():
    with pytest.raises(ValueError):
        threshold_metrics([0, 1], [0.2, 0.8], [0.5], false_negative_cost=5)


def test_probability_metrics_separates_ranking_and_calibration():
    metrics = probability_metrics([0, 0, 1, 1], [0.1, 0.3, 0.7, 0.9])
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["brier_score"] < 0.1
