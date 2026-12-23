import importlib
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


with patch("joblib.load", return_value={"model": None, "threshold": 0.5}):
    api = importlib.import_module("app.main")


@pytest.fixture
def client():
    return TestClient(api.app)


def test_root_endpoint_returns_welcome_message(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to churn prediction."}


def test_prediction_endpoint_returns_expected_response_shape(client, valid_user_payload, monkeypatch):
    class FakeModel:
        def predict_proba(self, X):
            return np.array([[0.2, 0.8]])

    monkeypatch.setattr(api, "pipeline", {"model": FakeModel(), "threshold": 0.5})
    response = client.post("/prediction", json=valid_user_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "Yes"
    assert body["churn_probability"] == pytest.approx(0.8)
    assert body["threshold"] == pytest.approx(0.5)


def test_prediction_endpoint_returns_no_when_probability_below_threshold(client, valid_user_payload, monkeypatch):
    class FakeModel:
        def predict_proba(self, X):
            return np.array([[0.8, 0.2]])

    monkeypatch.setattr(api, "pipeline", {"model": FakeModel(), "threshold": 0.5})
    response = client.post("/prediction", json=valid_user_payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == "No"


def test_prediction_endpoint_rejects_age_below_18(client, valid_user_payload):
    valid_user_payload["age"] = 17
    response = client.post("/prediction", json=valid_user_payload)
    assert response.status_code == 422


def test_prediction_endpoint_rejects_invalid_category(client, valid_user_payload):
    valid_user_payload["gender"] = "Other"
    response = client.post("/prediction", json=valid_user_payload)
    assert response.status_code == 422


def test_prediction_endpoint_rejects_negative_total_charges(client, valid_user_payload):
    valid_user_payload["TotalCharges"] = -1
    response = client.post("/prediction", json=valid_user_payload)
    assert response.status_code == 422
