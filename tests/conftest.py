"""Shared fixtures and import-path setup for the churn project tests."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
APP_DIR = PROJECT_ROOT / "app"

# The project currently uses imports such as `from data...` and `from schemas...`.
# Add their source directories so pytest can import the existing application code.
for path in (str(SRC_DIR), str(APP_DIR), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.encoding import create_encoder


@pytest.fixture
def raw_telco_like_data():
    return pd.DataFrame(
        {
            "customerID": ["A", "B", "C", "D"],
            "tenure": [1, 12, 24, 48],
            "MonthlyCharges": [29.9, 55.0, 70.5, 99.0],
            "TotalCharges": ["29.9", " 660.0 ", "", "4752.0"],
            "Contract": ["Month-to-month", "One year", "Two year", "Month-to-month"],
            "Churn": ["Yes", "No", "No", "Yes"],
        }
    )


@pytest.fixture
def sample_X_y():
    X = pd.DataFrame(
        {
            "tenure": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "MonthlyCharges": [25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80],
            "Contract": ["Month-to-month", "One year", "Two year"] * 4,
            "InternetService": ["DSL", "Fiber optic", "No"] * 4,
        }
    )
    y = pd.Series([0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1], name="Churn")
    return X, y


@pytest.fixture
def trained_logistic_pipeline(sample_X_y):
    X, y = sample_X_y
    model = Pipeline(
        [
            ("encoder", create_encoder(X)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(X, y)
    return model


@pytest.fixture
def valid_user_payload():
    return {
        "gender": "Female",
        "age": 35,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "Yes",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 65.5,
        "TotalCharges": 786.0,
    }
