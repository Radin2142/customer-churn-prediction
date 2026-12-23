import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from evaluation.threshold_optimizer import optimize_threshold


def test_optimizer_returns_best_result_and_results_dataframe(trained_logistic_pipeline, sample_X_y):
    X, y = sample_X_y
    best, results = optimize_threshold(trained_logistic_pipeline, X, y, cost_fn=100, cost_fp=30)
    assert isinstance(best, dict)
    assert isinstance(results, pd.DataFrame)
    assert {"threshold", "TP", "FP", "TN", "FN", "total_cost"}.issubset(results.columns)
    assert best["total_cost"] == results["total_cost"].min()


def test_optimizer_uses_only_supplied_threshold_candidates(trained_logistic_pipeline, sample_X_y):
    X, y = sample_X_y
    candidates = [0.2, 0.5, 0.8]
    _, results = optimize_threshold(
        trained_logistic_pipeline, X, y, cost_fn=100, cost_fp=30, thresholds=candidates
    )
    assert results["threshold"].tolist() == candidates


def test_optimizer_thresholds_are_between_zero_and_one(trained_logistic_pipeline, sample_X_y):
    X, y = sample_X_y
    _, results = optimize_threshold(trained_logistic_pipeline, X, y, cost_fn=100, cost_fp=30)
    assert results["threshold"].between(0, 1).all()


def test_optimizer_calculates_cost_correctly(trained_logistic_pipeline, sample_X_y):
    X, y = sample_X_y
    best, _ = optimize_threshold(
        trained_logistic_pipeline, X, y, cost_fn=100, cost_fp=30, thresholds=[0.5]
    )
    expected = best["FN"] * 100 + best["FP"] * 30
    assert best["total_cost"] == expected


def test_optimizer_rejects_model_without_predict_proba(sample_X_y):
    X, y = sample_X_y
    class ModelWithoutProbabilities:
        classes_ = np.array([0, 1])

    with pytest.raises(ValueError, match="predict_proba"):
        optimize_threshold(ModelWithoutProbabilities(), X, y, cost_fn=100, cost_fp=30)


def test_optimizer_rejects_missing_positive_class(sample_X_y):
    X, _ = sample_X_y
    y = pd.Series([0] * len(X))
    model = DummyClassifier(strategy="most_frequent").fit(X, y)
    with pytest.raises(ValueError, match="Positive class"):
        optimize_threshold(model, X, y, cost_fn=100, cost_fp=30)
