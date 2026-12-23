import numpy as np
from sklearn.pipeline import Pipeline

from model.train import get_models, train_model


def test_get_models_returns_expected_model_names(sample_X_y):
    X, _ = sample_X_y
    models = get_models(X)
    assert set(models) == {"Dummy", "Logistic Regression", "Random Forest", "KNN", "XGB"}


def test_logistic_regression_pipeline_can_fit_and_predict(sample_X_y):
    X, y = sample_X_y
    model = get_models(X)["Logistic Regression"]
    assert isinstance(model, Pipeline)
    trained = train_model(model, X, y)
    predictions = trained.predict(X)
    assert len(predictions) == len(y)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_logistic_regression_pipeline_returns_valid_probabilities(sample_X_y):
    X, y = sample_X_y
    model = train_model(get_models(X)["Logistic Regression"], X, y)
    probabilities = model.predict_proba(X)
    assert probabilities.shape == (len(X), 2)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_train_model_returns_the_fitted_model(sample_X_y):
    X, y = sample_X_y
    model = get_models(X)["Logistic Regression"]
    returned = train_model(model, X, y)
    assert returned is model
    assert hasattr(returned, "classes_")
