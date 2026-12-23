import joblib
from pathlib import Path

import model.train as train_module


def test_save_model_creates_loadable_artifact(tmp_path, monkeypatch, trained_logistic_pipeline):
    fake_train_file = tmp_path / "src" / "model" / "train.py"
    fake_train_file.parent.mkdir(parents=True)
    fake_train_file.touch()
    monkeypatch.setattr(train_module, "__file__", str(fake_train_file))

    train_module.save_model(trained_logistic_pipeline, threshold=0.37, model_name="test-model")

    artifact_path = tmp_path / "model" / "test-model.joblib"
    assert artifact_path.exists()
    artifact = joblib.load(artifact_path)
    assert set(artifact) == {"model", "threshold"}
    assert artifact["threshold"] == 0.37


def test_saved_model_preserves_predictions(tmp_path, monkeypatch, trained_logistic_pipeline, sample_X_y):
    X, _ = sample_X_y
    expected = trained_logistic_pipeline.predict_proba(X)

    fake_train_file = tmp_path / "src" / "model" / "train.py"
    fake_train_file.parent.mkdir(parents=True)
    fake_train_file.touch()
    monkeypatch.setattr(train_module, "__file__", str(fake_train_file))
    train_module.save_model(trained_logistic_pipeline, threshold=0.42, model_name="round-trip")

    artifact = joblib.load(tmp_path / "model" / "round-trip.joblib")
    actual = artifact["model"].predict_proba(X)
    assert artifact["threshold"] == 0.42
    import numpy as np
    np.testing.assert_allclose(actual, expected)
