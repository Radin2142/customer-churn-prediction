import pandas as pd

import pipeline.data_pipeline as data_pipeline


def test_data_prepare_returns_train_validation_test_data(monkeypatch):
    raw = pd.DataFrame(
        {
            "tenure": [1, 2, 3, 4, 5, 6],
            "TotalCharges": ["10", "20", "30", "40", "50", "60"],
            "Churn": ["No", "Yes", "No", "Yes", "No", "Yes"],
        }
    )
    X_train = pd.DataFrame({"tenure": [1, 2]})
    X_val = pd.DataFrame({"tenure": [3, 4]})
    X_test = pd.DataFrame({"tenure": [5, 6]})
    y_train = pd.Series(["No", "Yes"])
    y_val = pd.Series(["No", "Yes"])
    y_test = pd.Series(["No", "Yes"])

    monkeypatch.setattr(data_pipeline, "load_data", lambda: raw.copy())
    monkeypatch.setattr(data_pipeline, "preprocess_data", lambda frame: frame)
    monkeypatch.setattr(
        data_pipeline,
        "splitter",
        lambda *args, **kwargs: (X_train, X_val, X_test, y_train, y_val, y_test),
    )

    result = data_pipeline.data_prepare()

    assert len(result) == 6
    assert result[0] is X_train
    assert result[1] is X_val
    assert result[2] is X_test
    assert result[3].tolist() == [0, 1]
    assert result[4].tolist() == [0, 1]
    assert result[5].tolist() == [0, 1]
