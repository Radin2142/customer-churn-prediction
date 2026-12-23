import json

import pytest
from sklearn.dummy import DummyClassifier

from evaluation.evaluation import evaluate


def test_evaluate_writes_metrics_json(tmp_path, monkeypatch, trained_logistic_pipeline, sample_X_y):
    X, y = sample_X_y
    monkeypatch.chdir(tmp_path)
    evaluate(
        model=trained_logistic_pipeline,
        X_test=X,
        y_test=y,
        directory="pytest-results",
        version_name="logistic-test",
        threshold=0.5,
        cost_fn=100,
        cost_fp=30,
    )

    result_path = tmp_path / "results" / "pytest-results" / "logistic-test.json"
    assert result_path.exists()
    with result_path.open(encoding="utf-8") as file:
        results = json.load(file)
    assert results["Threshold"] == 0.5
    assert "precision" in results
    assert "recall" in results
    assert "f1" in results
    assert "roc_auc" in results
    assert "pr_auc" in results
    assert "total_cost" in results
    assert set(results["confusion matrix"]) == {
        "False positive", "True positive", "True negative", "False negative"
    }


def test_evaluate_rejects_model_without_predict_proba(tmp_path, monkeypatch, sample_X_y):
    X, y = sample_X_y
    class ModelWithoutProbabilities:
        classes_ = [0, 1]

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="predict_proba"):
        evaluate(ModelWithoutProbabilities(), X, y)
