"""Tests for orchestration and selected-model persistence in src/main.py."""
import importlib.util
from pathlib import Path

SRC_MAIN = Path(__file__).resolve().parents[1] / "src" / "main.py"
spec = importlib.util.spec_from_file_location("training_main", SRC_MAIN)
training_main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training_main)


def test_main_saves_threshold_for_lowest_validation_cost_model(monkeypatch):
    X = object()
    y = object()
    model_a = object()
    model_b = object()
    saved = {}

    monkeypatch.setattr(training_main, "data_prepare", lambda: (X, X, X, y, y, y))
    monkeypatch.setattr(training_main, "get_models", lambda _X: {"Model A": model_a, "Model B": model_b})
    monkeypatch.setattr(training_main, "train_model", lambda model, _X, _y: model)

    thresholds = iter([
        ({"threshold": 0.25, "total_cost": 10}, None),
        ({"threshold": 0.75, "total_cost": 20}, None),
    ])
    monkeypatch.setattr(training_main, "optimize_threshold", lambda **kwargs: next(thresholds))
    monkeypatch.setattr(training_main, "evaluate", lambda **kwargs: None)
    monkeypatch.setattr(
        training_main,
        "save_model",
        lambda model, threshold, model_name: saved.update(
            model=model, threshold=threshold, model_name=model_name
        ),
    )

    training_main.main()

    assert saved["model"] is model_a
    assert saved["model_name"] == "Model A"
    assert saved["threshold"] == 0.25
